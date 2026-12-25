// Main executable of "Voice Agent.app": becomes the project's Python running app.py.
// A compiled binary (not a shell script) so macOS launches the bundle normally and
// attributes microphone / app-control permissions to "Voice Agent".
// PROJECT_DIR is baked in at build time by scripts/build_app.sh.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(void) {
    char log_path[1024];
    snprintf(log_path, sizeof log_path, "%s/Library/Logs/offline-voice-agent.log", getenv("HOME"));
    int fd = open(log_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        dup2(fd, STDOUT_FILENO);
        dup2(fd, STDERR_FILENO);
        close(fd);
    }
    setenv("HF_HUB_OFFLINE", "1", 1);   // models are already downloaded; never touch the network
    setenv("PYTHONUNBUFFERED", "1", 1);
    if (chdir(PROJECT_DIR) != 0) {
        perror("chdir");
        return 1;
    }
    char *argv[] = {PROJECT_DIR "/.venv/bin/python", PROJECT_DIR "/app.py", NULL};
    execv(argv[0], argv);
    perror("execv");
    return 1;
}
