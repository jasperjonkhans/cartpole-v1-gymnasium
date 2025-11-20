import gymnasium as gym
from agent import Agent
from trainer import DQNTrainer
import torch
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
import datetime 
import argparse

def main():
    parser = argparse.ArgumentParser(description="DQN CartPole")
    
    parser.add_argument(
        '--mode', '-m',
        type=str,
        default="train",
        choices=["train", "play"],
        help='Mode: train or play'
    )
    
    parser.add_argument(
        '--path', '-p',
        type=str,
        default="model_weights_20251120_154828.pth",
        help='Path to model weights for playing'
    )
    
    parser.add_argument(
        '--record-video',
        action='store_true',
        help='Record videos during play mode'
    )
    
    args = parser.parse_args()
    
    layersize = 16
    model = torch.nn.Sequential(
        torch.nn.Linear(4, layersize),
        torch.nn.ReLU(),
        torch.nn.Linear(layersize, layersize),
        torch.nn.ReLU(),
        torch.nn.Linear(layersize, 2)
    )
    
    if args.mode == "train":
        env = gym.make("CartPole-v1")
        agent = Agent(env)
        trainer = DQNTrainer(model=model, agent=agent)
        trained_model = trainer.train(pow(2, 13))
        
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = f"model_weights_{timestamp}.pth"
        torch.save(trained_model.state_dict(), model_path)
        print(f"model saved to: {model_path}")
        
    else:  # play mode
        print(f"loading from: {args.path}")
        
        if args.record_video:
            env = gym.make("CartPole-v1", render_mode="rgb_array")
            env = RecordVideo(env, video_folder="videos", name_prefix="eval", 
                            episode_trigger=lambda ep: True)
            env = RecordEpisodeStatistics(env)
        else:
            env = gym.make("CartPole-v1", render_mode="human")
        
        agent = Agent(env)
        model.load_state_dict(torch.load(args.path))
        
        while True:
            reward = agent.play(model)
            print(f"episode reward: {reward}")
        

if __name__ == "__main__":
    main()
