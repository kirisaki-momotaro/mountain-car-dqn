# Mountain Car — Learning to Build Momentum

**February–March 2024** · Python, PyTorch and OpenAI Gym

The car starts in a valley with too little power to drive straight up the right hill. Going left first gives it room to build speed on the way back. I trained a Deep Q-Network (DQN) to choose when to push and when to coast.

<p align="center">
  <img src="test_run.gif" width="488" alt="Recorded Mountain Car run showing the car building momentum between the two hills.">
</p>

*Recorded test run in MountainCar-v0 using the saved network.*

## Choosing a move

The [network](model.py) takes two numbers, **position and velocity**. Two hidden layers of 128 units each turn them into three scores, one for pushing left, one for coasting and one for pushing right. During the [test run](test.py), the agent chooses the highest score.

## Learning from speed

The [training loop](train.py) adds the car’s absolute velocity to the reward from Gym. Speed counts in either direction, so a fast trip to the left can help even though the flag is on the right.

[Replay memory](memory.py) keeps up to 10,000 recent steps. The [trainer](trainer.py) samples 128 at a time and uses a second, more slowly updated network to estimate future rewards.

## Watch the agent

With Python, PyTorch, NumPy, Gym and Pygame installed, run `python test.py` from the repository root. It loads the [saved weights](models/pnet.pt) and opens a window. Press Ctrl+C in the terminal to stop.

Running `python train.py` starts a new training session and can overwrite the saved weights.
