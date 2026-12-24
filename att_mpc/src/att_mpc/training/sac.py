"""SAC updates on joint transitions collected with the MPC in the loop."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from .policy import AttentionCritic, LocalActor

torch.distributions.Distribution.set_default_validate_args(False)

MIN_LOG_ALPHA = -5.5
MAX_LOG_ALPHA = -0.5


class ReplayBuffer:
    """Contiguous ring buffer with lazy geometric growth for fast vectorized sampling."""

    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.position = self.size = self._allocated = 0
        self.storage = None

    def _ensure_allocated(self, needed, shapes):
        if self.storage is None:
            initial = min(self.capacity, max(needed, 4096))
            self.storage = [np.empty((initial, *shape), dtype=np.float32) for shape in shapes]
            self._allocated = initial
            return
        if needed <= self._allocated or self._allocated >= self.capacity:
            return
        new_alloc = min(self.capacity, max(needed, self._allocated * 2))
        grown = []
        for array in self.storage:
            expanded = np.empty((new_alloc, *array.shape[1:]), dtype=np.float32)
            expanded[:self.size] = array[:self.size]
            grown.append(expanded)
        self.storage = grown
        self._allocated = new_alloc

    def add(self, obs, action, reward, next_obs, terminated):
        items = (
            np.asarray(obs["state"], dtype=np.float32),
            np.asarray(obs["lidar"], dtype=np.float32),
            np.asarray(action, dtype=np.float32),
            np.asarray(reward, dtype=np.float32),
            np.asarray(next_obs["state"], dtype=np.float32),
            np.asarray(next_obs["lidar"], dtype=np.float32),
            np.float32(terminated),
        )
        self._ensure_allocated(min(self.capacity, self.size + 1), tuple(item.shape for item in items))
        row = self.position
        for array, item in zip(self.storage, items, strict=True):
            array[row] = item
        self.position = (row + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(self, state, lidar, action, reward, next_state, next_lidar, terminated):
        items = (state, lidar, action, reward, next_state, next_lidar, terminated)
        count = len(state)
        if count == 0:
            return
        if count >= self.capacity:
            items = tuple(np.asarray(item[-self.capacity:], dtype=np.float32) for item in items)
            count = self.capacity
        self._ensure_allocated(min(self.capacity, self.size + count), tuple(item.shape[1:] for item in items))
        first = min(count, self.capacity - self.position)
        second = count - first
        for array, item in zip(self.storage, items, strict=True):
            array[self.position:self.position + first] = item[:first]
            if second:
                array[:second] = item[first:]
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample_arrays(self, batch):
        indices = self.rng.integers(self.size, size=batch)
        return tuple(array[indices] for array in self.storage)

    def sample(self, batch, device):
        return tuple(torch.as_tensor(column, device=device) for column in self.sample_arrays(batch))


class AttentionSAC:
    def __init__(self, agents, state_size, scan_size, device, *, learning_rate, gamma, tau, reward_scale):
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.actor = LocalActor(state_size, scan_size).to(self.device)
        self.critic = AttentionCritic(state_size, scan_size, agents).to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.log_alpha = torch.tensor(np.log(0.05), dtype=torch.float32, device=self.device, requires_grad=True)
        opt_kwargs = {"lr": learning_rate}
        if self.use_cuda:
            opt_kwargs.update(fused=True, capturable=True)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), **opt_kwargs)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), **opt_kwargs)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], **opt_kwargs)
        self.gamma, self.tau, self.reward_scale = gamma, tau, reward_scale
        self._actor_params = list(self.actor.parameters())
        self._critic_params = list(self.critic.parameters())
        self._target_params = list(self.target.parameters())
        self._critic_float_bufs = [b for b in self.critic.buffers() if b.is_floating_point()]
        self._target_float_bufs = [b for b in self.target.buffers() if b.is_floating_point()]
        self._non_float_buf_pairs = [
            (tb, ob) for tb, ob in zip(self.target.buffers(), self.critic.buffers(), strict=True)
            if not tb.is_floating_point()
        ]
        self._graph_cache = None

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        state = torch.as_tensor(obs["state"], device=self.device)
        scan = torch.as_tensor(obs["lidar"], device=self.device)
        actions, _ = self.actor(state, scan, deterministic)
        return actions.cpu().numpy()

    def _update_step(self, state, scan, nominal, reward, next_state, next_scan, terminated):
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_actions, next_log_probs = self.actor(next_state, next_scan)
            t1, t2 = self.target(next_state, next_scan, next_actions)
            target = self.reward_scale * reward + self.gamma * (1 - terminated[:, None]) * (
                torch.minimum(t1, t2) - alpha * next_log_probs
            )
        q1, q2 = self.critic(state, scan, nominal)
        critic_loss = F.smooth_l1_loss(q1, target, beta=10.0) + F.smooth_l1_loss(q2, target, beta=10.0)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._critic_params, 1.0, foreach=self.use_cuda)
        self.critic_optimizer.step()

        for p in self._critic_params:
            p.requires_grad_(False)
        actions, log_probs = self.actor(state, scan)
        q1, q2 = self.critic(state, scan, actions)
        actor_loss = (alpha * log_probs - torch.minimum(q1, q2)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._actor_params, 0.2, foreach=self.use_cuda)
        self.actor_optimizer.step()
        for p in self._critic_params:
            p.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (log_probs.detach() - 2)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            self.log_alpha.clamp_(MIN_LOG_ALPHA, MAX_LOG_ALPHA)
            if self.use_cuda:
                torch._foreach_lerp_(self._target_params, self._critic_params, self.tau)
                if self._target_float_bufs:
                    torch._foreach_copy_(self._target_float_bufs, self._critic_float_bufs)
                for tb, ob in self._non_float_buf_pairs:
                    tb.copy_(ob)
            else:
                for target_p, online_p in zip(self._target_params, self._critic_params, strict=True):
                    target_p.lerp_(online_p, self.tau)
                for target_b, online_b in zip(self.target.buffers(), self.critic.buffers(), strict=True):
                    target_b.copy_(online_b)
        return actor_loss.detach(), critic_loss.detach(), self.log_alpha.detach().exp()

    def _build_cuda_graph(self, sample_arrays):
        static_inputs = tuple(torch.empty_like(torch.from_numpy(arr), device=self.device) for arr in sample_arrays)
        for buf, arr in zip(static_inputs, sample_arrays, strict=True):
            buf.copy_(torch.from_numpy(arr))

        saved_actor = {k: v.clone() for k, v in self.actor.state_dict().items()}
        saved_critic = {k: v.clone() for k, v in self.critic.state_dict().items()}
        saved_target = {k: v.clone() for k, v in self.target.state_dict().items()}
        saved_alpha = self.log_alpha.detach().clone()
        optimizers = (self.actor_optimizer, self.critic_optimizer, self.alpha_optimizer)
        saved_opt_states = [
            {p: {k: v.clone() for k, v in p_state.items() if torch.is_tensor(v)}
             for p, p_state in opt.state.items()}
            for opt in optimizers
        ]

        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                self._update_step(*static_inputs)
        torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)

        with torch.no_grad():
            for module, saved in ((self.actor, saved_actor), (self.critic, saved_critic), (self.target, saved_target)):
                for key, tensor in module.state_dict().items():
                    tensor.copy_(saved[key])
            self.log_alpha.copy_(saved_alpha)
            for opt, saved_state in zip(optimizers, saved_opt_states, strict=True):
                for p, p_state in opt.state.items():
                    prior = saved_state.get(p)
                    for key, tensor in p_state.items():
                        if torch.is_tensor(tensor):
                            if prior is not None and key in prior:
                                tensor.copy_(prior[key].to(device=tensor.device, dtype=tensor.dtype))
                            else:
                                tensor.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = self._update_step(*static_inputs)
        self._graph_cache = (sample_arrays[0].shape[0], static_inputs, graph, outputs)

    def update_many(self, replay, batch_size, steps=1):
        if steps < 1:
            return {}
        if not self.use_cuda:
            for _ in range(steps):
                batch = replay.sample(batch_size, self.device)
                actor_loss, critic_loss, alpha = self._update_step(*batch)
            return {"actor_loss": float(actor_loss), "critic_loss": float(critic_loss), "alpha": float(alpha)}

        for _ in range(steps):
            arrays = replay.sample_arrays(batch_size)
            if self._graph_cache is None or self._graph_cache[0] != batch_size:
                self._build_cuda_graph(arrays)
            _, static_inputs, graph, outputs = self._graph_cache
            for buf, arr in zip(static_inputs, arrays, strict=True):
                buf.copy_(torch.from_numpy(arr))
            graph.replay()
        actor_loss, critic_loss, alpha = outputs
        return {"actor_loss": float(actor_loss), "critic_loss": float(critic_loss), "alpha": float(alpha)}

    def update(self, replay, batch_size):
        return self.update_many(replay, batch_size, steps=1)

    def checkpoint(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
        }

    def initialize_from(self, saved):
        """Transfer the actor, critic and their optimizers across scenarios."""
        self._graph_cache = None
        self.actor.load_state_dict(saved["actor"])
        self.critic.load_state_dict(saved["critic"])
        self.target.load_state_dict(self.critic.state_dict())
        self.actor_optimizer.load_state_dict(saved["actor_optimizer"])
        self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        if self.use_cuda:
            for opt in (self.actor_optimizer, self.critic_optimizer):
                for p_state in opt.state.values():
                    if "step" in p_state and torch.is_tensor(p_state["step"]):
                        p_state["step"] = p_state["step"].to(device=self.device, dtype=torch.float32)
