# CartPole DQN

This repository trains and evaluates a Deep Q-Network for Gymnasium's CartPole environment, locally or on a remote CUDA host.

## Language

**Training Run**:
One reproducible optimization execution defined by its training configuration, model configuration, metrics, and resulting Checkpoint.
_Avoid_: Job, session

**Evaluation**:
A finite set of episodes that measures a Checkpoint without modifying it.
_Avoid_: Play mode, test run

**Checkpoint**:
A portable file containing model weights and the metadata needed to reconstruct the Q-network.
_Avoid_: Weights file, model file

**Tracking Run**:
The MLflow record corresponding to a Training Run, including parameters, step metrics, Checkpoint, summary, and model artifact.
_Avoid_: Log, experiment result

**Remote Run**:
A Training Run executed in an isolated workspace on an SSH-accessible CUDA host after synchronizing the repository with rsync.
_Avoid_: Deployment, remote job
