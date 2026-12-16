#include "native.hpp"
namespace engine::cli {
int server_command(int argc, char** argv) {
    if (argc == 4 && std::string_view(argv[1]) == "--resident-worker") {
        return serve_worker(argv[2], argv[3]);
    }
    if (argc >= 2) {
        for (const std::string_view cmd : {"serve",
                                           "load",
                                           "clear-cache",
                                           "launch",
                                           "list",
                                           "ls",
                                           "ps",
                                           "show",
                                           "stop",
                                           "create",
                                           "pack-experts",
                                           "rm",
                                           "pull"}) {
            if (cmd == argv[1]) {
                return ks::main_cli(argc, argv);
            }
        }
    }
    return -1;
}
} // namespace engine::cli
