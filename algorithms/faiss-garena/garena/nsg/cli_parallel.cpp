#include "adapter.h"

int main(int argc, char** argv) {
    return garena::driver::run_parallel<garena::nsg::ParallelAdapter>(argc, argv);
}
