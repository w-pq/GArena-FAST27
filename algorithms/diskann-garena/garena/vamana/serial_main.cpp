#include "adapter.h"

int main(int argc, char** argv) {
    return garena::driver::run_serial<garena::vamana::SerialAdapter>(argc, argv);
}
