#include <stdint.h>
#include <stdlib.h>
static int freed;
int freed_count(void) {return freed;}
int32_t *fresh_buffer(void) {
    int32_t *p = malloc(3*sizeof(*p));
    if (!p) return NULL;
    p[0]=3; p[1]=7; p[2]=11;
    return p;
}
void release_buffer(void *p) {free(p); ++freed;}
int witness_callback(int (*fn)(void)) {return fn();}
