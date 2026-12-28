// SPDX-License-Identifier: GPL-3.0-or-later
// Blender build 02f0899d78e3, Windows x64 ONLY. Text.lines gives the
// address of the public first RNA TextLine. DNA_text_types.h and
// BKE txt_to_buf: exact length bytes joined with one LF; no final extra LF.
// No cached pointer, allocation, callbacks, writes, or detached work.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <excpt.h>

namespace {
struct Line {
    const Line *next,*prev;
    const char *body,*format;
    std::int32_t length;
    char pad[4];
};
static_assert(sizeof(Line)==40 && offsetof(Line,length)==32 && offsetof(Line,body)==16);
int compare_text(const void *address, const char *bytes, std::size_t size) noexcept {
    if(!address || !bytes || size==0 || size>8*1024*1024) return -1;
    const Line *prev=nullptr;
    std::size_t offset=0;
    for (std::size_t n=0;n<250000;++n) {
        if(!address || (reinterpret_cast<std::uintptr_t>(address) & 7)) return -1;
        Line row;
        std::memcpy(&row,address,sizeof(row));
        if(row.prev!=prev || row.length<0 || !row.body) return -1;
        const auto width=static_cast<std::size_t>(row.length);
        if(width>size-offset) return 0;
        if(width && std::memcmp(row.body,bytes+offset,width)!=0) return 0;
        offset+=width;
        if(!row.next) return offset==size;
        if(offset==size || bytes[offset]!='\n') return 0;
        ++offset;
        prev=static_cast<const Line*>(address);
        address=row.next;
    }
    return -1;
}
}
extern "C" __declspec(dllexport) int toon_text_match_53(const void* first,
    const char* bytes, std::size_t size) noexcept {
    __try { return compare_text(first,bytes,size); }
    __except(GetExceptionCode()==0xc0000005u ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return -1;
    }
}
