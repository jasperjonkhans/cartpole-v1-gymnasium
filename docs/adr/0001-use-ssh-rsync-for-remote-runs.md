# Use SSH and rsync for Remote Runs

The CLI synchronizes the current repository into an isolated workspace on an SSH-accessible CUDA host, provisions the locked uv environment, executes the same `cartpole-dqn train` interface with `--device cuda`, and downloads artifacts. We chose this over a pre-maintained remote checkout or NVIDIA Docker because it keeps one execution interface and reproducible source snapshot without requiring container infrastructure; SSH key handling remains outside the repository.
