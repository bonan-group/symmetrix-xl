// Linux x86-64 qualification only. NVRTC is resolved with dlsym on an
// explicit library handle, so a normal LD_PRELOAD symbol would miss it.
#define _GNU_SOURCE
#include <link.h>
#include <string.h>
#include <unistd.h>

unsigned int la_version(unsigned int version) {
    return version;
}

unsigned int la_objopen(struct link_map* map, Lmid_t id, uintptr_t* cookie) {
    return LA_FLG_BINDTO | LA_FLG_BINDFROM;
}

static int reject_compile(void* program, int count, const char* const* options) {
    static const char message[] = "unexpected nvrtcCompileProgram\n";
    if (write(STDERR_FILENO, message, sizeof(message) - 1) < 0) {
        _exit(87);
    }
    _exit(86);
}

uintptr_t la_symbind64(Elf64_Sym* symbol, unsigned int index, uintptr_t* caller,
                       uintptr_t* provider, unsigned int* flags, const char* name) {
    if (strcmp(name, "nvrtcCompileProgram") == 0) {
        return (uintptr_t)reject_compile;
    }
    return symbol->st_value;
}
