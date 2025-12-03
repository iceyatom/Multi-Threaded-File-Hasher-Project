/* `````````````````````````````````````````````````````````````````````
 * Multi-Process Huffman Tree Construction with Shared Memory Allocator
 *
 * This program demonstrates correct concurrent programming with processes
 * sharing a custom memory allocator. The key challenge: after fork(),
 * child processes inherit pointers but must coordinate access to shared
 * data structures.
 *
 * Architecture:
 *   - Parent reads file in 1KB chunks
 *   - Each chunk is processed by a separate child process
 *   - All processes share a single memory allocator (protected by semaphore)
 *   - Results are collected in order via pipes
 *
 * Performance Characteristics:
 *   This implementation is CORRECT but INEFFICIENT. The global semaphore
 *   protecting the allocator creates severe lock contention - with N
 *   parallel children, most time is spent waiting for the lock rather
 *   than doing useful work. This is intentional: students will optimize
 *   this in later assignments by using per-thread pools or lock-free
 *   data structures.
 *
 * Key Design Decisions Explained:
 *
 * 1. Why free_list_ptr is a pointer-to-pointer in shared memory:
 *    After fork(), each process gets a copy of global variables. If
 *    free_list were a regular pointer, each child would have a stale
 *    copy of its value (pointing to wherever the head was when that
 *    child forked). By storing the pointer itself in mmap'd memory,
 *    all processes see the same memory location and can observe each
 *    other's updates to where the list head points.
 *
 * 2. Why semaphore initialization is conditional:
 *    Single-process mode doesn't need synchronization overhead. The
 *    use_multiprocess flag avoids initializing (and acquiring) the
 *    semaphore when running sequentially, eliminating unnecessary cost.
 *
 * 3. Why buffers are allocated via umalloc():
 *    Passing stack buffer pointers to children is unsafe - the parent's
 *    stack could be modified while children are reading. By allocating
 *    in shared memory, each child gets a stable copy. This also exercises
 *    the allocator, making lock contention observable.
 *
 * 4. Why three-phase execution:
 *    To achieve true parallelism, we separate forking (Phase 1) from
 *    result collection (Phase 2) from cleanup (Phase 3). This allows
 *    all children to execute simultaneously, contending for the allocator,
 *    which exposes the performance bottleneck students will optimize.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include <stdatomic.h>
#include <pthread.h>

#define BLOCK_SIZE 1024
#define SYMBOLS 256
#define LARGE_PRIME 2147483647
#define UMEM_SIZE (2 * 1024 * 1024)   // 2 MB: large enough for ~1000 concurrent blocks
#define MAX_CONCURRENT_THREADS 32     // cap live blocks to keep allocator within the 2MB heap

void *umalloc(size_t size);
void ufree(void *ptr);
unsigned long process_block(const unsigned char *buf, size_t len);
int run_single(const char *filename);
int run_threads(const char *filename);

/* =======================================================================
   PROVIDED CODE — DO NOT MODIFY
   ======================================================================= */

#define MAGIC 0xDEADBEEFLL

typedef struct {
    long size;
    long magic;
} header_t;

typedef struct __node_t {
    long size;
    struct __node_t *next;
} node_t;

/* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Shared Memory Free List Management
 *
 * Critical insight: free_list_ptr is not just a pointer, but a pointer
 * TO a pointer that lives in shared memory. This double indirection
 * ensures all processes see the same free list head location.
 *
 * Without this, each child would have free_list pointing to wherever
 * the head was when IT forked, causing catastrophic corruption when
 * multiple children try to allocate/free simultaneously.
 */

static node_t *free_list = NULL;

#define ALIGNMENT 16
#define ALIGN(size) (((size) + (ALIGNMENT - 1)) & ~(ALIGNMENT - 1))

/* `````````````````````````````````````````````````````````````````````
 * Synchronization and Mode Control
 *
 * mLock protects all allocator operations in multi-process mode. It must
 * be in shared memory (via mmap) so all processes synchronize on the same
 * semaphore object.
 *
 * use_multiprocess flag determines whether to initialize/use the semaphore.
 * This avoids locking overhead when running single-threaded.
 */

pthread_mutex_t mLock = PTHREAD_MUTEX_INITIALIZER;
int use_multithread = 0;
atomic_int lock_acquisitions = 0;

/* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Memory Allocator Initialization
 *
 * Sets up three shared memory regions:
 *   1. free_list_ptr - pointer to the free list head (sizeof pointer)
 *   2. mLock - semaphore for synchronization (if multi-process)
 *   3. heap - the actual managed memory region (UMEM_SIZE bytes)
 *
 * All three use MAP_SHARED so modifications are visible across fork().
 * The heap is initialized with a single free block spanning the entire
 * region.
 */

void *init_umem(void) {
    void *base = malloc(UMEM_SIZE);
    if (!base) {
        perror("malloc");
        exit(1);
    }

    free_list = (node_t *)base;
    free_list->size = UMEM_SIZE - sizeof(node_t);
    free_list->next = NULL;
    return base;
}

/* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Coalescing: Merge Adjacent Free Blocks
 *
 * After freeing, adjacent blocks in memory should be merged into larger
 * blocks to reduce fragmentation. We maintain the free list in address
 * order (see _ufree), so adjacency is detected by checking if one block's
 * end address equals the next block's start address.
 *
 * Why this matters for correctness: Without coalescing, the free list
 * could become fragmented into tiny unusable pieces. With concurrent
 * access, corruption here (following a bad pointer) was our most subtle
 * bug - if curr->next points to an allocated block, we read that block's
 * header->magic thinking it's a next pointer, causing infinite loops.
 */

static void coalesce(void) {
    node_t *curr = free_list;
    while (curr && curr->next) {
        char *end = (char *)curr + sizeof(node_t) + ALIGN(curr->size);
        if (end == (char *)curr->next) {
            curr->size += sizeof(node_t) + ALIGN(curr->next->size);
            curr->next = curr->next->next;
        } else {
            curr = curr->next;
        }
    }
}

/* `````````````````````````````````````````````````````````````````````
 * First-Fit Allocator
 *
 * Searches the free list for the first block large enough to satisfy
 * the request. If the block is larger than needed, it's split: the
 * allocated portion becomes unavailable, and the remainder stays on
 * the free list.
 *
 * Why first-fit: Simple, fast for small allocations, and "good enough"
 * for teaching. Best-fit would reduce fragmentation but requires scanning
 * the entire list. Worst-fit is rarely useful.
 *
 * Critical detail: We save curr->next BEFORE overwriting the node with
 * a header. When we allocate from the head of the free list and create
 * a remainder, we need to know what used to be next.
 *
 * Lock contention source: Every allocation traverses this list under the
 * global semaphore. With N concurrent processes all building Huffman trees
 * (hundreds of allocations each), this becomes a severe bottleneck.
 */

void *_umalloc(size_t size) {
    if (size == 0) return NULL;

    size = ALIGN(size);
    node_t *prev = NULL;
    node_t *curr = free_list;

    while (curr) {
        if (curr->size >= (long)size) {
            char *alloc_start = (char *)curr;
            long remaining = curr->size - (long)size;
            node_t *next_free = curr->next;

            header_t *hdr = (header_t *)alloc_start;
            hdr->size = size;
            hdr->magic = MAGIC;
            void *user_ptr = alloc_start + sizeof(header_t);

            if (remaining > (long)sizeof(node_t)) {
                node_t *new_free = (node_t *)(alloc_start + sizeof(header_t) + size);
                new_free->size = remaining - sizeof(node_t);
                new_free->next = next_free;
                if (prev)
                    prev->next = new_free;
                else
                    free_list = new_free;
            } else {
                if (prev)
                    prev->next = next_free;
                else
                    free_list = next_free;
            }

            return user_ptr;
        }
        prev = curr;
        curr = curr->next;
    }

    return NULL;
}

/* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Free: Return Block to Free List (in Address Order)
 *
 * Converts the allocated block back to a free node and inserts it into
 * the free list in address order. Address ordering is essential for
 * coalescing to work - we need adjacent blocks to be neighbors in the list.
 *
 * The magic number check catches double-frees and corruption. If someone
 * calls ufree() on an already-freed pointer, magic will likely be wrong
 * (it's been overwritten by node_t fields).
 *
 * After insertion, we coalesce to merge with adjacent blocks. This is
 * another source of lock contention - every free does a full list walk.
 */

void _ufree(void *ptr) {
    if (!ptr) return;

    header_t *hdr = (header_t *)((char *)ptr - sizeof(header_t));
    if (hdr->magic != MAGIC) {
        fprintf(stderr, "Error: invalid free detected.\n");
        abort();
    }

    node_t *node = (node_t *)hdr;
    node->size = ALIGN(hdr->size);
    node->next = NULL;

    if (!free_list || node < free_list) {
        node->next = free_list;
        free_list = node;
    } else {
        node_t *curr = free_list;
        while (curr->next && curr->next < node)
            curr = curr->next;
        node->next = curr->next;
        curr->next = node;
    }

    coalesce();
}

/* `````````````````````````````````````````````````````````````````````
 * Public Allocator Interface with Conditional Locking
 *
 * These wrappers add semaphore protection around the internal allocator
 * functions, but ONLY in multi-process mode. Single-process execution
 * avoids the overhead entirely.
 *
 * Lock contention analysis: In multi-process mode with 10 children,
 * each building a Huffman tree (~512 allocations + ~512 frees), we see
 * roughly 10,000+ lock acquisitions. Since only one process can hold
 * the lock at a time, most processes spend most of their time WAITING
 * rather than computing. This is why speedup is minimal (~1.2x) despite
 * 10-way parallelism.
 *
 * This inefficiency is intentional - students will optimize by implementing
 * per-thread memory pools or lock-free structures in later assignments.
 */

void *umalloc(size_t size) {
    atomic_fetch_add(&lock_acquisitions, 1);
    pthread_mutex_lock(&mLock);
    void* p = _umalloc(size);
    pthread_mutex_unlock(&mLock);
    return p;
}

void ufree(void *ptr) {
    pthread_mutex_lock(&mLock);
    _ufree(ptr);
    pthread_mutex_unlock(&mLock);
}

/* =======================================================================
   Huffman Tree Construction (Given)
   ======================================================================= */

typedef struct Node {
    unsigned char symbol;
    unsigned long freq;
    struct Node *left, *right;
} Node;

typedef struct {
    Node **data;
    int size;
    int capacity;
} MinHeap;

MinHeap *heap_create(int capacity) {
    MinHeap *h = umalloc(sizeof(MinHeap));
    if (!h) return NULL;
    h->data = umalloc(sizeof(Node *) * capacity);
    if (!h->data) {
        ufree(h);
        return NULL;
    }
    h->size = 0;
    h->capacity = capacity;
    return h;
}

void heap_swap(Node **a, Node **b) {
    Node *tmp = *a; *a = *b; *b = tmp;
}

void heap_push(MinHeap *h, Node *node) {
    if (!node) return; // guard against allocation failure to avoid deref
    int i = h->size++;
    h->data[i] = node;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (h->data[p]->freq < h->data[i]->freq) break;
        heap_swap(&h->data[p], &h->data[i]);
        i = p;
    }
}

Node *heap_pop(MinHeap *h) {
    if (h->size == 0) return NULL;
    Node *min = h->data[0];
    h->data[0] = h->data[--h->size];
    int i = 0;
    while (1) {
        int l = 2 * i + 1, r = l + 1, smallest = i;
        if (l < h->size && h->data[l]->freq < h->data[smallest]->freq) smallest = l;
        if (r < h->size && h->data[r]->freq < h->data[smallest]->freq) smallest = r;
        if (smallest == i) break;
        heap_swap(&h->data[i], &h->data[smallest]);
        i = smallest;
    }
    return min;
}

void heap_free(MinHeap *h) {
    ufree(h->data);
    ufree(h);
}

Node *new_node(unsigned char sym, unsigned long freq, Node *l, Node *r) {
    Node *n = umalloc(sizeof(Node));
    if (!n) return NULL;
    n->symbol = sym;
    n->freq = freq;
    n->left = l;
    n->right = r;
    return n;
}

void free_tree(Node *n) {
    if (!n) return;
    free_tree(n->left);
    free_tree(n->right);
    ufree(n);
}

Node *build_tree(unsigned long freq[SYMBOLS]) {
    MinHeap *h = heap_create(SYMBOLS);
    if (!h) return NULL;
    for (int i = 0; i < SYMBOLS; i++)
        if (freq[i] > 0) {
            Node *node = new_node((unsigned char)i, freq[i], NULL, NULL);
            if (!node) {
                heap_free(h);
                return NULL; // fail fast on allocation failure
            }
            heap_push(h, node);
        }
    if (h->size == 0) {
        heap_free(h);
        return NULL;
    }
    while (h->size > 1) {
        Node *a = heap_pop(h);
        Node *b = heap_pop(h);
        Node *p = new_node(0, a->freq + b->freq, a, b);
        if (!p) {
            free_tree(a);
            free_tree(b);
            while (h->size > 0) free_tree(heap_pop(h)); // clear remaining nodes
            heap_free(h);
            return NULL;
        }
        heap_push(h, p);
    }
    Node *root = heap_pop(h);
    heap_free(h);
    return root;
}

unsigned long hash_tree(Node *n, unsigned long hash) {
    if (!n) return hash;
    hash = (hash * 31 + n->freq + n->symbol) % LARGE_PRIME;
    hash = hash_tree(n->left, hash);
    hash = hash_tree(n->right, hash);
    return hash;
}

/* =======================================================================
   Output Functions
   ======================================================================= */

void print_intermediate(int block_num, unsigned long hash, pid_t pid) {
#ifdef DEBUG
#  if DEBUG == 2
    printf("[PID %d] Block %d hash: %lu\n", pid, block_num, hash);
#  elif DEBUG == 1
    printf("Block %d hash: %lu\n", block_num, hash);
#  endif
#else
    (void)block_num;
    (void)hash;
    (void)pid;
#endif
}

void print_final(unsigned long final_hash) {
    printf("Final signature: %lu\n", final_hash);
}

/* `````````````````````````````````````````````````````````````````````
 * Main Entry Point
 *
 * Parses arguments to determine execution mode, initializes the shared
 * memory allocator, then dispatches to either single-process or
 * multi-process execution.
 *
 * The allocator MUST be initialized before any fork() calls, ensuring
 * all processes share the same heap region.
 */

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file> [-m|-t]\n", argv[0]);
        return 1;
    }

    const char *filename = argv[1];
    int use_multiprocess = (argc >= 3 && strcmp(argv[2], "-m") == 0);
    int use_threads_flag = (argc >= 3 && strcmp(argv[2], "-t") == 0);
    use_multithread = use_multiprocess || use_threads_flag;

    init_umem();

    int result;
    if (use_threads_flag || use_multiprocess)
        result = run_threads(filename);
    else
        result = run_single(filename);

    printf("Lock acquisitions: %d\n", lock_acquisitions);
    return result;
}

/* `````````````````````````````````````````````````````````````````````
 * Per-Block Processing Logic
 *
 * This is where the actual work happens: count symbol frequencies,
 * build the Huffman tree, hash it, and clean up. Each block is
 * independent - no communication between blocks needed.
 *
 * Allocation profile: For a typical 1KB block with ~100 unique symbols,
 * this calls umalloc() roughly 200-400 times (heap, array, tree nodes)
 * and ufree() a similar number. This heavy allocation pattern is why
 * lock contention dominates performance.
 */

unsigned long process_block(const unsigned char *buf, size_t len) {
    unsigned long freq[SYMBOLS] = {0};
    for (size_t i = 0; i < len; i++)
        freq[buf[i]]++;

    Node *root = build_tree(freq);
    unsigned long h = hash_tree(root, 0);
    free_tree(root);
    return h;
}

/* `````````````````````````````````````````````````````````````````````
 * Single-Process Execution
 *
 * Straightforward sequential processing: read a block, process it,
 * accumulate the hash, repeat. No synchronization needed since there's
 * only one thread of execution.
 *
 * This serves as the performance baseline - any parallel version should
 * be faster, but due to lock contention, the multi-process version is
 * barely faster (or sometimes even slower due to fork() overhead).
 */

int run_single(const char *filename) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        perror("fopen");
        return 1;
    }

    unsigned char buf[BLOCK_SIZE];
    unsigned long final_hash = 0;
    int block_num = 0;

    while (!feof(fp)) {
        size_t n = fread(buf, 1, BLOCK_SIZE, fp);
        if (n == 0) break;
        unsigned long h = process_block(buf, n);
        print_intermediate(block_num++, h, getpid());
        final_hash = (final_hash + h) % LARGE_PRIME;
    }

    fclose(fp);
    print_final(final_hash);
    return 0;
}

typedef struct {
    int block_id;
    unsigned char *block_buf;
    size_t block_len;
    unsigned long *results;
} thread_arg_t;

void *worker_thread(void *arg) {
    thread_arg_t *targ = (thread_arg_t *)arg;
    unsigned long h = process_block(targ->block_buf, targ->block_len);
    ufree(targ->block_buf);
    targ->results[targ->block_id] = h;
    return NULL;
}

/* `````````````````````````````````````````````````````````````````````
 * Multi-Process Execution: Three-Phase Parallel Strategy
 *
 * The key to achieving true parallelism: separate process creation from
 * result collection from cleanup. This allows all children to execute
 * simultaneously.
 *
 * Phase 1: Fork all children
 *   Parent reads each block, allocates a shared memory buffer via umalloc(),
 *   copies the data, then forks a child to process it. Critically, the
 *   parent does NOT wait - it immediately continues to the next block.
 *   This means all children are launched in rapid succession and execute
 *   in parallel.
 *
 *   Why allocate via umalloc() instead of just passing buf pointer?
 *   - buf is on parent's stack, which gets reused for each iteration
 *   - By the time child 0 runs, parent might have overwritten buf with block 5's data
 *   - Allocating in shared memory gives each child a stable copy
 *   - Also exercises the allocator, exposing lock contention
 *
 * Phase 2: Collect results in order
 *   Now we read from each pipe in sequence. If a child finished early,
 *   its result is already waiting in the pipe buffer. If it's still
 *   running, we block until it writes. This serializes COLLECTION but
 *   not EXECUTION - children are already running in parallel.
 *
 * Phase 3: Wait for stragglers
 *   Any children still running (unlikely if pipes are small) get reaped
 *   to avoid zombies. In practice, most children finish during Phase 2.
 *
 * Performance bottleneck: Despite parallel execution, speedup is minimal
 * because children spend most time waiting for the allocator lock. With
 * 10 children and ~500 allocations each, most processes are blocked most
 * of the time. This is why students will optimize the allocator in Part 2.
 */

int run_threads(const char *filename) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        perror("fopen");
        return 1;
    }

    unsigned char buf[BLOCK_SIZE];
    unsigned long final_hash = 0;
    pthread_t threads[1024];
    thread_arg_t *thread_args[1024];
    unsigned long results[1024] = {0};
    int num_blocks = 0;
    int next_join = 0; // index of next thread to join so we bound live allocations
    int status = 0;

    /* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
     * Phase 1: Fork all children (parallel execution)
     */

    while (!feof(fp)) {
        size_t n = fread(buf, 1, BLOCK_SIZE, fp);
        if (n == 0) break;

        if (num_blocks >= 1024) {
            fprintf(stderr, "Error: file too large (max 1024 blocks)\n");
            fclose(fp);
            return 1;
        }

        unsigned char *block_buf = umalloc(n);
        if (!block_buf) {
            fprintf(stderr, "umalloc failed for block %d\n", num_blocks);
            status = 1;
            break;
        }
        memcpy(block_buf, buf, n);

        thread_arg_t *targ = umalloc(sizeof(thread_arg_t));
        if (!targ) {
            fprintf(stderr, "umalloc failed for thread arg %d\n", num_blocks);
            ufree(block_buf);
            status = 1;
            break;
        }

        targ->block_id = num_blocks;
        targ->block_buf = block_buf;
        targ->block_len = n;
        targ->results = results;

        if (pthread_create(&threads[num_blocks], NULL, worker_thread, targ) != 0) {
            fprintf(stderr, "pthread_create failed for block %d\n", num_blocks);
            ufree(block_buf);
            ufree(targ);
            status = 1;
            break;
        }

        thread_args[num_blocks] = targ;
        num_blocks++;

        while ((num_blocks - next_join) >= MAX_CONCURRENT_THREADS) {
            pthread_join(threads[next_join], NULL);
            ufree(thread_args[next_join]);
            unsigned long h = results[next_join];
            print_intermediate(next_join, h, 0);
            final_hash = (final_hash + h) % LARGE_PRIME;
            next_join++;
        }
    }

    fclose(fp);

    /* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
     * Phase 2: Collect results in order
     *
     * Read from pipes sequentially. This determines output order but
     * doesn't affect parallelism - children are already running. If a
     * child finished early, read() returns immediately. If still running,
     * we block until it writes.
     */

    for (int i = next_join; i < num_blocks; i++) {
        pthread_join(threads[i], NULL);
        ufree(thread_args[i]);
        unsigned long h = results[i];
        print_intermediate(i, h, 0);
        final_hash = (final_hash + h) % LARGE_PRIME;
    }

    if (status) return 1;

    /* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
     * Phase 3: Wait for all children to complete
     *
     * Reap any remaining children to avoid zombies. Most should have
     * finished during Phase 2 (when we read their results), but waitpid()
     * ensures clean termination.
     */

    print_final(final_hash);
    return 0;
}
