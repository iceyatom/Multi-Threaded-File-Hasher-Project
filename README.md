# Managed Memory with More Concurrency and Threads

**Jonathan Herman — CSC139**

## Part 1: Threaded Conversion summary
I added the threaded mode by converting the original multi-process hashing path into a thread-based execution flow. Instead of forking child processes and collecting results through pipes, I now create one pthread per block using `pthread_create` and gather their results with `pthread_join`. Since threads naturally share the same address space, each worker writes its hash directly into a shared `results[]` array, removing the need for pipes or any interprocess communication. I also replaced the process-shared semaphore with a `pthread` mutex and swapped out the shared `mmap` heap for a normal heap-backed region allocated with `malloc`, because threads already share globals and heap memory without additional setup. Finally, I updated the mode-selection logic so the `-t` flag triggers this new multi-threaded execution mode.

Working through this redesign also clarified the key differences between threading and the prior multi-process model. The process version must rely on a shared mmap region and a process-shared semaphore to coordinate allocator access, since forked processes receive private copies of the heap and cannot safely share allocator metadata without explicit shared memory. It also depends on pipes to return computed hashes because separate processes cannot write into shared arrays.

As part of improving robustness in the new threaded architecture, I capped the number of live worker threads to avoid exhausting the 2 MB custom heap, dynamically sized all thread structures based on input file size so larger files no longer hit the 1024-block limit, and added safer allocation checks so Huffman helpers fail cleanly rather than segfault when umalloc runs out of space.

## Part 2: Strategy A: Per-Thread Memory Pools
### Optimization Strategy
I implemented Strategy A by giving each worker its own small bump-pointer pool carved from the allocator on first use, so most `umalloc` calls skip the global lock. A bump-pointer pool is a fast per-thread allocator that hands out memory by simply advancing a pointer inside a private slab, eliminating lock contention for the vast majority of allocations. Allocations go to the per-thread slab until it fills, then fall back to the shared free list under the mutex. Frees simply return if the pointer is inside the caller’s pool, otherwise they lock and go through `_ufree` to avoid leaks. This keeps pool-local traffic lock-free while preserving a synchronized fallback path for cross-thread allocations and deallocations.

I later decided to try and make the program run based on peak live concurrency rather than total blocks with a cap to avoid multi-GB heaps on large inputs. Each thread now gets a computed slab (floored at 32 KB and capped by its heap share), initialized in `thread_pool_init`. `umalloc` serves from that slab lock-free and refills it in one locked chunk when needed. Block buffers and thread args use `malloc/free` to bypass the shared allocator, pool-owned frees stay lock-free, other frees lock around `_ufree`, and pools are released when a worker finishes. The threading layer also uses `realloc`-backed arrays so there is no 1024-block cap while live concurrency remains bounded.

### Preformance Report
#### 0 Bytes
Both implementations returned a final signature of 0 and completed without errors. This confirms that the threading layer correctly handles the no-work case—no threads are spawned, no allocator paths are exercised, and the system exits cleanly without crashes or undefined behavior. It establishes a correctness baseline for all other file-size tests.

#### 100 Bytes
For a small input that does not fill even a single block, both modes produced the same final signature, but the multithreaded path acquired the allocator lock twice. This reflects minimal but unavoidable synchronization during thread setup and teardown, even though the work itself is trivial. The result shows that the threaded mode behaves correctly on tiny workloads but cannot realize a speedup due to the fixed overhead of coordinating workers.

#### 1 KB
At 1 KB—still a sub-block workload—the threaded version acquired the lock only 2 times, compared to 511 lock acquisitions in single-threaded mode. Although the runtime difference is small at this scale, the lock-count reduction demonstrates that per-thread slabs and the new allocator design are already eliminating nearly all contention. This test highlights how quickly the benefits appear, even far below meaningful file sizes.

#### 1 MB
This is the first file size where timing differences become visible. Single-threaded mode completed in 0.28 seconds, while the threaded version finished in 0.03 seconds, almost an order-of-magnitude improvement. This illustrates the point where worker threads begin operating in parallel for long enough to amortize creation overhead, and where the lock-free fast path inside each thread’s slab noticeably reduces allocator synchronization costs.

#### 500 MB
At a large, realistic workload, performance diverges dramatically. The single-threaded implementation took 2 minutes 17.5 seconds, while the multithreaded version completed in 14.62 seconds. This confirms that the combination of concurrency, per-thread bump-pointer pools, and controlled synchronization yields substantial real-world speedups. It also validates that the heap-cap, thread-cap, and dynamic-slab strategies scale correctly under sustained load without exhausting the custom allocator.

#### 1GB
At the 1 GB scale, the performance gap widens even further. The single-threaded mode completed in 4 minutes 41 seconds, while the multithreaded implementation finished in 29.2 seconds. This demonstrates that the allocator’s per-thread slabs and the capped worker-thread model continue to scale smoothly at large input sizes without exhausting the custom heap or incurring excessive synchronization. The near-10× speedup confirms that the threaded design maintains high throughput even under sustained, gigabyte-scale workloads.

### Reflection
The move from a globally locked allocator to a hybrid slab-plus-fallback design eliminated the majority of lock contention and showed how sensitive the program’s runtime was to memory-allocation path length. Basing allocator sizing on peak concurrency rather than total blocks also made the system more scalable and prevented pathological heap sizes on large inputs. The results validate the strategy: even modest slab sizes produced significant speedups, and refining the allocator to align with real concurrency patterns yielded near-order-of-magnitude improvements in both lock pressure and end-to-end performance.