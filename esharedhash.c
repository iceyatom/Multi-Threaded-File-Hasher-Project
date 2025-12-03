/*
 * Jonathan Herman
 * CSC 139-04 - Fall 2025
 * PROJECT [OS] :: Managed Memory with More Concurrency - and Threads
*/

/* `````````````````````````````````````````````````````````````````````
 * Multi-Threaded Huffman Tree Construction with a Per-Thread Pool Allocator
 *
 * This program builds Huffman trees in parallel with pthreads that share a
 * custom allocator. Each worker thread gets its own bump-pointer slab to make
 * most allocations lock-free; only slab refills hit the global free list under
 * a mutex.
 *
 * Architecture:
 *   - Main thread reads the file in 1KB chunks
 *   - Each chunk is handed to a worker pthread
 *   - Threads share a single allocator but mostly stay in per-thread pools
 *   - Results are collected in order after threads complete
 *
 * Performance Characteristics:
 *   The per-thread slabs avoid the global mutex for nearly all allocations.
 *   When a slab is exhausted, a refill grabs the mutex once to carve another
 *   chunk from the shared free list. This sharply reduces lock contention
 *   versus a single global lock on every allocation/free.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <stdint.h>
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
static void *_umalloc(size_t size);
static void _ufree(void *ptr);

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
 * Shared Free List Management
 *
 * A single free list backs all per-thread slabs. Threads rarely touch it
 * directly—only when grabbing a new slab or freeing non-pool allocations—
 * so contention stays low while correctness is preserved.
 */

static node_t *free_list = NULL;

#define ALIGNMENT 16
#define ALIGN(size) (((size) + (ALIGNMENT - 1)) & ~(ALIGNMENT - 1))

/* `````````````````````````````````````````````````````````````````````
 * Synchronization and Mode Control
 *
 * mLock protects allocator operations that touch the shared free list. Most
 * allocations stay inside per-thread slabs, so the mutex is only taken on slab
 * refills or frees of non-pool pointers. use_multithread toggles locking.
 */

pthread_mutex_t mLock = PTHREAD_MUTEX_INITIALIZER;
int use_multithread = 0;
atomic_int lock_acquisitions = 0;
static __thread char *pool_start = NULL;
static __thread char *pool_current = NULL;
static __thread size_t pool_size = 0;
static __thread int pool_initialized = 0;
static __thread int pool_released = 0;
static __thread void *pool_user_ptr = NULL;
static size_t heap_size = UMEM_SIZE;
static size_t pool_chunk_size = 0;

/* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Memory Allocator Initialization
 *
 * Allocates a single heap via malloc (sized to expected live concurrency),
 * seeds the free list with one large block, and leaves mLock in process
 * memory for pthread synchronization.
 */

void *init_umem(void) {
    void *base = malloc(heap_size);
    if (!base) {
        perror("malloc");
        exit(1);
    }

    free_list = (node_t *)base;
    free_list->size = (long)(heap_size - sizeof(node_t));
    free_list->next = NULL;
    return base;
}

static void thread_pool_init(void) {
    if (pool_initialized) return;
    // Pick an initial slab sized for expected live workers; keep within total heap.
    size_t chunk = pool_chunk_size ? pool_chunk_size : ALIGN(64 * 1024);
    size_t max_chunk = heap_size / MAX_CONCURRENT_THREADS;
    if (chunk > max_chunk) chunk = ALIGN(max_chunk);
    atomic_fetch_add(&lock_acquisitions, 1);
    pthread_mutex_lock(&mLock);
    void *user_ptr = _umalloc(chunk - sizeof(header_t));
    pthread_mutex_unlock(&mLock);
    if (!user_ptr) return;
    header_t *hdr = (header_t *)((char *)user_ptr - sizeof(header_t));
    pool_start = (char *)hdr;
    pool_size = hdr->size + sizeof(header_t);
    pool_current = pool_start + sizeof(header_t);
    pool_initialized = 1;
    pool_released = 0;
    pool_user_ptr = user_ptr;
}

static void release_thread_pool(void) {
    if (!pool_initialized || pool_released) return;
    // Only release once per thread; slab pointers become invalid after this.
    atomic_fetch_add(&lock_acquisitions, 1);
    pthread_mutex_lock(&mLock);
    _ufree(pool_user_ptr);
    pthread_mutex_unlock(&mLock);
    pool_released = 1;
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

static void *_umalloc(size_t size) {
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

static void _ufree(void *ptr) {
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
 * Public Allocator Interface with Per-Thread Slabs
 *
 * Threads allocate from their private slab without taking mLock. When the
 * slab is exhausted, a refill grabs mLock once to carve another chunk from
 * the shared free list. Frees of non-slab pointers also take the lock to
 * return memory safely.
 */

void *umalloc(size_t size) {
    if (use_multithread) {
        if (!pool_initialized) thread_pool_init();
        if (!pool_initialized) {
            // Pool failed; fall back to global allocator under lock.
            atomic_fetch_add(&lock_acquisitions, 1);
            pthread_mutex_lock(&mLock);
            void* p = _umalloc(size);
            pthread_mutex_unlock(&mLock);
            return p;
        }
        size_t aligned = ALIGN(size);
        size_t total = ALIGN(aligned + sizeof(header_t));
        size_t used = (size_t)(pool_current - pool_start);
        if (used + total <= pool_size) {
            // Fast path: bump inside thread-local slab, no locking.
            header_t *hdr = (header_t *)pool_current;
            hdr->size = aligned;
            hdr->magic = MAGIC;
            void *user_ptr = pool_current + sizeof(header_t);
            pool_current += total;
            return user_ptr;
        }
        // Slab exhausted: grab a fresh chunk once under the mutex.
        atomic_fetch_add(&lock_acquisitions, 1);
        pthread_mutex_lock(&mLock);
        size_t chunk = pool_chunk_size ? pool_chunk_size : pool_size;
        void *user_ptr = _umalloc(chunk - sizeof(header_t));
        if (user_ptr) {
            header_t *hdr = (header_t *)((char *)user_ptr - sizeof(header_t));
            pool_start = (char *)hdr;
            pool_size = hdr->size + sizeof(header_t);
            pool_current = pool_start + sizeof(header_t);
        }
        pthread_mutex_unlock(&mLock);
        if (user_ptr) {
            header_t *hdr = (header_t *)pool_current;
            hdr->size = aligned;
            hdr->magic = MAGIC;
            void *ret = pool_current + sizeof(header_t);
            pool_current += total;
            return ret;
        }
        // Last resort: just use the global allocator under lock.
        atomic_fetch_add(&lock_acquisitions, 1);
        pthread_mutex_lock(&mLock);
        void* p = _umalloc(size);
        pthread_mutex_unlock(&mLock);
        return p;
    }
    return _umalloc(size);
}

void ufree(void *ptr) {
    if (!ptr) return;
    if (use_multithread) {
        char *cptr = (char *)ptr;
        if (pool_initialized && pool_start && pool_size > 0 &&
            cptr >= pool_start && cptr < pool_start + pool_size) {
            // Bump-pointer slab owns this range; freed wholesale on release.
            return;
        }
        atomic_fetch_add(&lock_acquisitions, 1);
        pthread_mutex_lock(&mLock);
        _ufree(ptr);
        pthread_mutex_unlock(&mLock);
        return;
    }
    _ufree(ptr);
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
 * allocator, then dispatches to either single-threaded or multi-threaded
 * execution. The allocator must be initialized before any threads launch so
 * they all see the same heap.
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

    struct stat st;
    if (stat(filename, &st) == 0 && st.st_size > 0) {
        // Rough budget so the pool can handle peak live blocks without fragmentation.
        size_t per_block_budget = ALIGN(BLOCK_SIZE * 20);
        size_t live_blocks = MAX_CONCURRENT_THREADS + 8; // small cushion
        size_t required = per_block_budget * live_blocks;
        size_t max_cap = 64 * 1024 * 1024; // avoid unbounded growth
        if (required > max_cap) required = max_cap;
        if (required > heap_size) heap_size = required;
        // Give each thread about half its slice up front to reduce refills.
        pool_chunk_size = ALIGN((heap_size / MAX_CONCURRENT_THREADS) / 2);
        if (pool_chunk_size < ALIGN(32 * 1024)) pool_chunk_size = ALIGN(32 * 1024);
    }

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
 * This serves as the performance baseline. The threaded version should
 * outperform this due to per-thread slabs avoiding most allocator locks.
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
    unsigned long result;
} thread_arg_t;

void *worker_thread(void *arg) {
    thread_arg_t *targ = (thread_arg_t *)arg;
    unsigned long h = process_block(targ->block_buf, targ->block_len);
    free(targ->block_buf);
    targ->result = h;
    release_thread_pool();
    return NULL;
}

/* `````````````````````````````````````````````````````````````````````
 * Multi-Threaded Execution: Batched Parallel Strategy
 *
 * The main thread reads blocks, spins up worker pthreads, and throttles the
 * number of live workers to MAX_CONCURRENT_THREADS. Results are collected in
 * block order after each worker completes so output is deterministic while
 * execution remains parallel.
 *
 * Block buffers and thread args use malloc/free (outside the shared allocator)
 * to avoid cross-thread contention; the Huffman tree allocations exercise the
 * per-thread slabs, keeping most allocator traffic lock-free.
 */

int run_threads(const char *filename) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        perror("fopen");
        return 1;
    }

    unsigned char buf[BLOCK_SIZE];
    unsigned long final_hash = 0;
    size_t cap = 64;
    pthread_t *threads = malloc(sizeof(pthread_t) * cap);
    thread_arg_t **thread_args = malloc(sizeof(thread_arg_t *) * cap);
    int num_blocks = 0;
    int next_join = 0; // index of next thread to join so we bound live allocations
    int status = 0;

    /* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
     * Phase 1: Fork all children (parallel execution)
     */

    while (!feof(fp)) {
        size_t n = fread(buf, 1, BLOCK_SIZE, fp);
        if (n == 0) break;

        if ((size_t)num_blocks >= cap) {
            size_t new_cap = cap * 2;
            pthread_t *new_threads = realloc(threads, sizeof(pthread_t) * new_cap);
            thread_arg_t **new_thread_args = realloc(thread_args, sizeof(thread_arg_t *) * new_cap);
            if (!new_threads || !new_thread_args) {
                fprintf(stderr, "Error: failed to grow thread arrays\n");
                free(new_threads);
                free(new_thread_args);
                free(threads);
                free(thread_args);
                fclose(fp);
                return 1;
            }
            threads = new_threads;
            thread_args = new_thread_args;
            cap = new_cap;
        }

        unsigned char *block_buf = malloc(n);
        if (!block_buf) {
            fprintf(stderr, "malloc failed for block %d\n", num_blocks);
            status = 1;
            break;
        }
        memcpy(block_buf, buf, n);

        thread_arg_t *targ = malloc(sizeof(thread_arg_t));
        if (!targ) {
            fprintf(stderr, "malloc failed for thread arg %d\n", num_blocks);
            free(block_buf);
            status = 1;
            break;
        }

        targ->block_id = num_blocks;
        targ->block_buf = block_buf;
        targ->block_len = n;

        if (pthread_create(&threads[num_blocks], NULL, worker_thread, targ) != 0) {
            fprintf(stderr, "pthread_create failed for block %d\n", num_blocks);
            free(block_buf);
            free(targ);
            status = 1;
            break;
        }

        thread_args[num_blocks] = targ;
        num_blocks++;

        while ((num_blocks - next_join) >= MAX_CONCURRENT_THREADS) {
            // Join oldest worker to cap live allocations and preserve output order.
            pthread_join(threads[next_join], NULL);
            unsigned long h = thread_args[next_join]->result;
            free(thread_args[next_join]);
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
        unsigned long h = thread_args[i]->result;
        free(thread_args[i]);
        print_intermediate(i, h, 0);
        final_hash = (final_hash + h) % LARGE_PRIME;
    }

    if (status) {
        free(threads);
        free(thread_args);
        return 1;
    }

    /* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
     * Phase 3: Wait for all children to complete
     *
     * Reap any remaining children to avoid zombies. Most should have
     * finished during Phase 2 (when we read their results), but waitpid()
     * ensures clean termination.
     */

    print_final(final_hash);
    free(threads);
    free(thread_args);
    return 0;
}
