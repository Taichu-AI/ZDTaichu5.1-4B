#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>

/* Never enter dlsym from a worker that may hold an SDK log/registry lock.
 * A concurrent dlopen constructor can hold the loader lock while waiting for
 * that SDK lock. Resolve forwarding symbols once, before application threads.
 * A bootstrap open before our constructor uses Linux openat without a loader
 * lookup; normal calls keep libc's existing open64 implementation. */
typedef int (*open_fn)(const char *,int,...);
typedef long (*sysconf_fn)(int);
typedef unsigned int (*concurrency_fn)(void);
static open_fn real_open64;
static sysconf_fn real_sysconf;
static concurrency_fn real_concurrency;
__attribute__((constructor)) static void resolve_forwarders(void) {
    real_sysconf=(sysconf_fn)dlsym(RTLD_NEXT,"sysconf");
    real_open64=(open_fn)dlsym(RTLD_NEXT,"open64");
    real_concurrency=(concurrency_fn)dlsym(RTLD_NEXT,
        "_ZNSt6thread20hardware_concurrencyEv");
}
/* These two image plugins prefer cgroup CPU sizing over hardware_concurrency.
 * Scope their sizing queries to the configured native worker limit. All physics
 * and application callers, normal files and file creation remain unchanged. */
static int image_caller(void *address) {
    Dl_info caller;
    return dladdr(address,&caller) && caller.dli_fname &&
        (strstr(caller.dli_fname,"/libcarb.imaging.plugin.so") ||
         strstr(caller.dli_fname,"/_omni_replicator_exrwriter.so"));
}
static long limit(void) {
    const char *value=getenv("ROBOHARNESS_NATIVE_WORKER_THREADS");
    long count=value?strtol(value,NULL,10):8;
    return count>=1 && count<=32 ? count : 0;
}
static int cpu_sizing_file(const char *path) {
    const char *known[]={"/sys/fs/cgroup/cpuset.cpus.effective", "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
        "/sys/fs/cgroup/cpuset/cpuset.cpus", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us", "/sys/fs/cgroup/cpuset.cpus", "/sys/fs/cgroup/cpu.max"};
    for(unsigned i=0;i<sizeof(known)/sizeof(known[0]);i++)if(!strcmp(path,known[i]))return 1;
    return 0;
}
int open64(const char *path,int flags,...) {
    mode_t mode=0;
    int needs_mode=flags&O_CREAT;
#ifdef O_TMPFILE
    needs_mode=needs_mode || (flags&O_TMPFILE)==O_TMPFILE;
#endif
    if(needs_mode){va_list args;va_start(args,flags);mode=(mode_t)va_arg(args,int);va_end(args);}
    if(path && (flags&O_ACCMODE)==O_RDONLY && cpu_sizing_file(path) && limit() && image_caller(__builtin_return_address(0))) {
        errno=ENOENT;return -1;
    }
    return real_open64 ? real_open64(path,flags,mode) :
        (int)syscall(SYS_openat,AT_FDCWD,path,flags,mode);
}
long sysconf(int name) {
    long count=limit();
    if(!real_sysconf){errno=ENOSYS;return -1;}
    long available=real_sysconf(name);
    if(count && available>count && (name==_SC_NPROCESSORS_ONLN || name==_SC_NPROCESSORS_CONF) && image_caller(__builtin_return_address(0)))return count;
    return available;
}
unsigned int image_hardware_concurrency(void) __asm__("_ZNSt6thread20hardware_concurrencyEv");
unsigned int image_hardware_concurrency(void) {
    unsigned int available=real_concurrency?real_concurrency():(unsigned int)sysconf(_SC_NPROCESSORS_ONLN);
    long count=limit();
    if(count && image_caller(__builtin_return_address(0)) && available>(unsigned int)count)return (unsigned int)count;
    return available;
}
