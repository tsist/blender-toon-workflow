// SPDX-License-Identifier: GPL-3.0-or-later
// Build-only compatibility for the source snapshot's explicit Windows C exports.
// Never included by the MSVC build. Unknown declspec arguments fail compilation.
#pragma once
#if !defined(__linux__) || !defined(__x86_64__) || defined(_WIN32)
#  error "This header is only for the Linux x86_64 source build"
#endif
#define TOON_LINUX_DECLSPEC_dllexport __attribute__((visibility("default")))
#define __declspec(name) TOON_LINUX_DECLSPEC_##name
#define __cdecl
