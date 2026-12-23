#pragma once

#include <stdio.h>
#include <stdlib.h>

/* Stays active in release builds, unlike assert(). */
#define CHECK(cond) do {                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                          \
        }                                                                     \
    } while (0)
