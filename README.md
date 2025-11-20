# CartPole-v1 DQN Implementation

## Description

A **Deep Q-Network** (**DQN**) implementation using PyTorch and TorchRL for solving the **CartPole-v1** environment from OpenAI Gymnasium. The agent learns to balance a pole on a cart using a basic **NN**.

**Note**: The DQNTrainer is made to train on ambiguous environments; this is why I saved the rewards even though they're constant.

## Usage

### Training
`python main.py --mode train`

### Playing
`python main.py --mode play --path my_model.pth`

### Playing with video recording
`python main.py --mode play --path my_model.pth --record-video`

**Note**: All arguments are optional, defaults can be seen in `main.py`.

## TODO

- Still have to tune hyperparameters and properly train the model. On my current hardware, training and testing is painfully slow. In the coming days, I will get my brother's old NVIDIA GTX 1060, enabling **GPU acceleration**.
- Refactor code
