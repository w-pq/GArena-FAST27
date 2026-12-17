#include "adapter.h"

int main(int argc, char** argv) {
    return garena::driver::run_parallel<garena::vamana::ParallelAdapter>(argc, argv);
}
