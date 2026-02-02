# cloud_env.py
import gymnasium as gym
import numpy as np
from gymnasium import spaces
import random

class PM:
    def __init__(self, cpu_cap=100.0, mem_cap=100.0):
        self.cpu_cap = cpu_cap
        self.mem_cap = mem_cap
        self.cpu_used = 0.0
        self.mem_used = 0.0
        self.power_on = True
        self.idle_since = 0  # steps idle

    def utilization(self):
        return self.cpu_used / max(1.0, self.cpu_cap)

class VM:
    def __init__(self, vm_id, cpu_req=10.0, mem_req=10.0):
        self.vm_id = vm_id
        self.cpu_req = cpu_req
        self.mem_req = mem_req
        self.host = None

class CloudEnv(gym.Env):
    """
    Gym-like environment for simplified cloud resource allocation.
    Action space compresses to: {NoOp, Migrate(vm, target_pm), PowerManage(pm)}.
    To keep action discrete, we enumerate candidate actions.
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, n_pms=6, n_vms=12, max_steps=200, top_k_candidates=3):
        super().__init__()
        self.n_pms = n_pms
        self.n_vms = n_vms
        self.max_steps = max_steps
        self.top_k = top_k_candidates

        # create PMs and VMs
        self.pms = [PM(cpu_cap=100.0, mem_cap=100.0) for _ in range(n_pms)]
        self.vms = [VM(vm_id=i, cpu_req=random.uniform(5, 30), mem_req=random.uniform(5,30)) for i in range(n_vms)]

        # observation: for each PM -> [util, powered_on, idle_norm], plus global stats
        obs_len = self.n_pms * 3 + 3  # add 3 summary features
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_len,), dtype=np.float32)

        # discrete actions by enumerating candidates:
        # action 0: NoOp
        # actions 1..M: Migrate top-k overloaded VMs to top-k target PMs => we define candidate list at each step
        # next chunk: PowerManage(pm_id) for each pm -> map to discrete index
        # We'll build action mapping dynamically in step() and require agent to choose valid action index.
        # To allow learning frameworks to have fixed size action space, we define a max_actions cap.
        self.max_actions = 1 + self.top_k * self.top_k + self.n_pms
        self.action_space = spaces.Discrete(self.max_actions)

        self.current_step = 0

    def reset(self, seed=None, options=None):
        """
        Resets the environment to its initial state.
        Compatible with Gymnasium API (returns obs, info).
        """
        super().reset(seed=seed)

        # reset PMs and VMs
        for pm in self.pms:
            pm.cpu_used = 0.0
            pm.mem_used = 0.0
            pm.power_on = True
            pm.idle_since = 0

        for vm in self.vms:
            vm.cpu_req = random.uniform(5, 30)
            vm.mem_req = random.uniform(5, 30)
            host = random.randrange(self.n_pms)
            vm.host = host
            self.pms[host].cpu_used += vm.cpu_req
            self.pms[host].mem_used += vm.mem_req

        self.current_step = 0
        self._build_action_candidates()

        obs = self._get_obs()
        info = {}  # optional extra info (can add metrics later)
        return obs, info


    def _get_obs(self):
        pm_feats = []
        overloaded = 0
        for pm in self.pms:
            util = pm.utilization()
            pm_feats.extend([util, 1.0 if pm.power_on else 0.0, min(1.0, pm.idle_since / 50.0)])
            if util > 1.0:
                overloaded += 1
        # summary: overloaded fraction, powered on fraction, avg util
        powered_on_frac = sum(1 for pm in self.pms if pm.power_on) / self.n_pms
        avg_util = np.mean([pm.utilization() for pm in self.pms])
        overloaded_frac = overloaded / self.n_pms
        obs = np.array(pm_feats + [powered_on_frac, avg_util, overloaded_frac], dtype=np.float32)
        return obs

    def _power_of_pm(self, pm: PM):
        # simple linear model: power = base + slope * util
        base = 50.0
        slope = 50.0
        if not pm.power_on:
            return 0.0
        else:
            return base + slope * pm.utilization()

    def _total_power(self):
        return sum(self._power_of_pm(pm) for pm in self.pms)

    def _build_action_candidates(self):
        # determine top-k overloaded VMs (by their host's util)
        vm_scores = []
        for vm in self.vms:
            host_util = self.pms[vm.host].utilization()
            vm_scores.append((host_util, vm))
        vm_scores.sort(reverse=True, key=lambda x: x[0])
        self.migrate_candidates = [vm for _, vm in vm_scores[:self.top_k]]

        # target PMs: powered on pm with lower util than source, plus powered off ones
        # For candidate enumeration, we select top_k PMs with lowest util
        pm_by_util = sorted(self.pms, key=lambda p: p.utilization())
        self.target_candidates = pm_by_util[:self.top_k]

        # build mapping from discrete action index to (type, args)
        self.action_map = {}
        idx = 0
        self.action_map[idx] = ("NoOp", None)  # idx 0
        idx += 1
        # migrate actions
        for vm in self.migrate_candidates:
            for target in self.target_candidates:
                if target is self.pms[vm.host]:
                    continue
                if idx >= self.max_actions: break
                self.action_map[idx] = ("Migrate", (vm.vm_id, self.pms.index(target)))
                idx += 1
        # power manage actions (toggle)
        for pm_id in range(self.n_pms):
            if idx >= self.max_actions: break
            self.action_map[idx] = ("PowerManage", (pm_id,))
            idx += 1
        # fill remaining indices as NoOp to keep action_space consistent
        while idx < self.max_actions:
            self.action_map[idx] = ("NoOp", None)
            idx += 1

    def step(self, action):
        self.current_step += 1

        # ---------------------------------
        # Decode action
        # ---------------------------------
        action_type, args = self.action_map.get(action, ("NoOp", None))

        migration_count = 0

        if action_type == "Migrate":
            vm_id, target_pm_id = args
            vm = self.vms[vm_id]
            src_pm = self.pms[vm.host]
            tgt_pm = self.pms[target_pm_id]

            if tgt_pm.power_on:
                # remove from source
                src_pm.cpu_used -= vm.cpu_req
                src_pm.mem_used -= vm.mem_req

                # add to target
                tgt_pm.cpu_used += vm.cpu_req
                tgt_pm.mem_used += vm.mem_req

                vm.host = target_pm_id
                migration_count = 1

        elif action_type == "PowerManage":
            pm_id = args[0]
            pm = self.pms[pm_id]
            pm.power_on = not pm.power_on
            if not pm.power_on:
                pm.cpu_used = 0.0
                pm.mem_used = 0.0

        # ---------------------------------
        # Update idle timers
        # ---------------------------------
        for pm in self.pms:
            if pm.utilization() < 0.05 and pm.power_on:
                pm.idle_since += 1
            else:
                pm.idle_since = 0

        # ---------------------------------
        # Metrics
        # ---------------------------------
        avg_util = np.mean([pm.utilization() for pm in self.pms if pm.power_on])

        overloaded_hosts = sum(1 for pm in self.pms if pm.utilization() > 1.0)

        total_power = sum(self._power_of_pm(pm) for pm in self.pms)
        max_power = self.n_pms * (50.0 + 50.0)  # base + slope

        # ---------------------------------
        # NEGATIVE COST-BASED REWARD
        # ---------------------------------
        active_utils = [pm.utilization() for pm in self.pms if pm.power_on]
        avg_util = np.mean(active_utils) if len(active_utils) > 0 else 0.0
        
        # Calculate individual cost components
        
        # 1. Utilization cost: penalize both under-utilization and over-utilization
        # Target utilization is around 0.7-0.8 (sweet spot for cloud efficiency)
        target_util = 0.75
        util_deviation = abs(avg_util - target_util)
        utilization_cost = util_deviation * 100.0  # scale up the cost
        
        # 2. Energy cost: based on total power consumption
        total_power = sum(self._power_of_pm(pm) for pm in self.pms)
        max_power = self.n_pms * 100.0  # max possible power
        energy_cost = (total_power / max_power) * 100.0
        
        # 3. QoS cost: heavily penalize overloaded hosts (SLA violations)
        overloaded_hosts = sum(1 for pm in self.pms if pm.utilization() > 1.0)
        qos_cost = overloaded_hosts * 50.0  # high penalty per violation
        
        # 4. Migration cost: penalize frequent migrations
        migration_cost = migration_count * 10.0
        
        # Weighted negative reward (all costs subtracted)
        lambda1 = 1.0   # utilization weight
        lambda2 = 0.8   # energy weight  
        lambda3 = 2.0   # QoS weight (highest - SLA violations are critical)
        lambda4 = 0.5   # migration weight
        
        reward = -(lambda1 * utilization_cost + 
                   lambda2 * energy_cost + 
                   lambda3 * qos_cost + 
                   lambda4 * migration_cost)
        
        # Sanity check
        if not np.isfinite(reward):
            reward = -1000.0  # large penalty for invalid states


        # ---------------------------------
        # Termination
        # ---------------------------------
        terminated = self.current_step >= self.max_steps
        truncated = False

        obs = self._get_obs()

        info = {
            "avg_util": avg_util,
            "util_cost": utilization_cost,
            "energy_cost": energy_cost,
            "qos_cost": qos_cost,
            "migration_cost": migration_cost,
            "total_cost": -reward,  # absolute cost value
            "power": total_power
        }

        self._build_action_candidates()

        return obs, reward, terminated, truncated, info

    def render(self):
        util = [round(pm.utilization(), 2) for pm in self.pms]
        print(f"Step {self.current_step} | PM utils: {util}")


