from agent import Agent
from torchrl.data import ReplayBuffer, LazyTensorStorage
import matplotlib.pyplot as plt
import torch
import numpy as np
import copy

class DQNTrainer:

    DISPLAY = True

    BATCHSIZE = pow(2, 8)
    MAX_BUFFERSIZE = pow(2, 8)
    EPSILON = 1
    MIN_EPSILON = 0.1
    EPSILON_DECAY_RATE = 0.9995
    GAMMA = 0.99
    TARGET_NET_UPDATE_FREQUENCY = pow(2, 12)
    LEARNING_RATE = 0.0005
    DTYPE = torch.float32

    def __init__(self, agent: Agent, model: torch.nn.Sequential):
        self.agent = agent
        self.policy_net = model
        self.target_net = copy.deepcopy(model)
        self.buffer = ReplayBuffer(storage=LazyTensorStorage(self.MAX_BUFFERSIZE))

        self.criterion = torch.nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), self.LEARNING_RATE)
    
    def gather_experience(self, steps):
        for i in range(steps):

            state_t = torch.tensor(self.agent.state())
            
            if np.random.random() > self.EPSILON:
                with torch.no_grad():
                    action_logits = self.policy_net(state_t)
                    action_t = action_logits.unsqueeze(0).argmax(dim=1)
            else:
                    action_t = torch.tensor(self.agent.action_space().sample(), dtype=torch.int8)
            
            next_state, reward, terminated, truncated = self.agent.step(action_t.item())
            
            done = terminated or truncated
            
            next_state_t = torch.tensor(next_state, dtype=self.DTYPE)
            reward_t = torch.tensor(reward, dtype=torch.int8)
            done_t = torch.tensor(float(done), dtype=torch.int8)

            self.buffer.add((state_t, action_t, next_state_t, reward_t, done_t))
            self.EPSILON = max(self.EPSILON * self.EPSILON_DECAY_RATE, self.MIN_EPSILON)

    @torch.no_grad()
    def forward(self, x):
        torch.tensor(x, dtype=self.DTYPE)
        return self.policy_net(x)

    def __trainstep(self):
        state, action, next_state, reward, done = self.buffer.sample(self.BATCHSIZE)
        
        reward = reward.squeeze()
        done = done.squeeze()
        action = action.squeeze().long()
        
        with torch.no_grad():
            next_q_values = torch.max(self.target_net(next_state), dim=1)[0]
            target = reward + (1 - done) * self.GAMMA * next_q_values

        policy_q = self.policy_net(state)
        target_q = policy_q.clone()

        target_q[torch.arange(target_q.size(0)), action] = target

        loss = self.criterion(policy_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.gather_experience(self.BATCHSIZE)
        return self.BATCHSIZE - torch.bincount(done)[0].item()
        #return self.BATCHSIZE / max(self.BATCHSIZE - torch.bincount(done)[0].item(), 1)

    def train(self, steps):

        if(len(self.buffer) < self.MAX_BUFFERSIZE):
            self.gather_experience(self.MAX_BUFFERSIZE - len(self.buffer))

        cur_x = 0
        best_x = cur_x

        if self.DISPLAY:
            plt.ion()
            x, y = [], []
            graph = plt.plot(x, y)[0]
            plt.ylim(0, self.BATCHSIZE)
            plt.xlabel(f"total batches trained | BATCHSIZE: {self.BATCHSIZE}")
            plt.ylabel(f"avg episode length | capped at 250")
            plt.title("training progess")

        for step in range(steps):
            cur_x += self.__trainstep()

            if step % 10 == 9:
                if self.DISPLAY:
                    #x.append(step * self.BATCHSIZE)
                    x.append(step)
                    #y.append(avg_done_count // 10)
                    y.append(10 * self.BATCHSIZE // cur_x)
                    graph.remove()
                    graph = plt.plot(x, y, color="b")[0]
                    plt.pause(0.000000000001)
                cur_x = 0

                if best_x * 1.1 < cur_x:
                    best_model = copy.deepcopy(self.policy_net)
        if self.DISPLAY:
            plt.show()
        return best_model
