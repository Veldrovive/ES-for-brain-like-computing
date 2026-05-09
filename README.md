# Low rank ES for brain-like learning

For explanation, view https://notebook.aidandevelops.com/Lab%20Notebook/Ideas/Low%20rank%20ES%20for%20brain-like%20learning/

## Initial experiments
We run a PyTorch test with a very simple approximator for the gradient of a delayed copy task to see how hyperparameters effect performance.

All tasks are trained for 4000 iterations and are attempting to copy a random real input in [-1, 1] with a delay of 5 timesteps.

![Activation comparison](./media/relu_tanh_comp.png)

ReLU performance better on average than tanh for the hidden state activation.

Not shown is comparison between tanh and relu with different hidden sizes. Relu is far more consistent and generally performs better.
We always use tanh on the output layer as we need a [-1, 1] output.

![Rank comparison](./media/rank_comp.png)

We get major diminishing returns after rank 2. Training with rank 1 does appear to perform worse though.

![Population size comparison](./media/pop_size_comp.png)

For this case we need a population size of at least 4096 and prefer 16384 before we reach diminishing returns.

![Hidden state size comparison](./media/hidden_state_size_comp.png)

With the current training method and task, smaller hidden sizes perform better. After around 256 neurons, performance decreases. I would like to see what happens if we have smaller clusters that communicate instead of a fully connected network.

![Noise scale comparison](./media/noise_sigma_comp.png)

Noise scale does not have a large effect. 0.07 seemed best for this task, but I assume that varies.

![Learning rate comparison](./media/lr_comp.png)

Learning rate also didn't have a large effect. 0.005 worked well, but so did 0.05 and 0.01.