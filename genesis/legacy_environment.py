from dataclasses import dataclass, asdict
import copy
import numpy as np
from gymnasium import spaces

ACTIONS = ['move', 'turn_left', 'turn_right', 'eat', 'attack', 'rest', 'reproduce']
DIRECTIONS = [(0,-1),(1,0),(0,1),(-1,0)]

@dataclass
class Config:
    seed: int = 42
    width: int = 40
    height: int = 30
    initial_population: int = 100
    predator_fraction: float = .2
    max_population: int = 200
    vision: int = 3
    food_rate: float = .012
    obstacle_fraction: float = .06
    max_age: int = 1500

    def __post_init__(self):
        if not (12 <= self.width <= 100 and 12 <= self.height <= 100):
            raise ValueError('Field dimensions must be 12..100')
        if not (2 <= self.initial_population <= self.max_population <= 1000):
            raise ValueError('Require 2 <= initial_population <= max_population <= 1000')
        if not (0 <= self.predator_fraction <= 1 and 0 <= self.food_rate <= .2 and 0 <= self.obstacle_fraction <= .3):
            raise ValueError('Invalid ecological rates')
        if self.initial_population > self.width*self.height*(1-self.obstacle_fraction)-1:
            raise ValueError('Population exceeds field capacity')
        if self.vision != 3:
            raise ValueError('V0.1 policy observation uses vision=3')
        if self.max_age < 10:
            raise ValueError('max_age must be >=10')

@dataclass
class Individual:
    id: int
    species: int
    x: int
    y: int
    heading: int
    energy: float = 65.
    health: float = 100.
    age: int = 0
    generation: int = 0
    cooldown: int = 0
    total_reward: float = 0.

class Ecosystem:
    """Local-observation multi-agent API. No centralized inputs enter policies.

    Birth/death IDs are dynamic; this is deliberately not a Gym single-agent Env.
    Gymnasium spaces describe each individual interface.
    """
    def __init__(self, config=None):
        self.config = config or Config()
        self.action_space = spaces.Discrete(7)
        self.observation_space = spaces.Box(0, 1, (204,), np.float32)
        self.reset()

    def reset(self):
        c = self.config
        self.rng = np.random.default_rng(c.seed)
        self.obstacles = self.rng.random((c.height,c.width)) < c.obstacle_fraction
        self.food = (self.rng.random((c.height,c.width)) < .25) & ~self.obstacles
        self.agents = {}
        self.next_id = 0
        cells = np.argwhere(~self.obstacles)
        self.rng.shuffle(cells)
        for i,(y,x) in enumerate(cells[:c.initial_population]):
            self._birth(int(i < round(c.initial_population*c.predator_fraction)), int(x),int(y))
        self.tick = 0
        self.counts = dict(deaths=0,births=0,food_consumed=0,kills=0,death_age_sum=0)
        self.reward_sum = 0.
        self.transitions = 0
        return self.observe()

    def _birth(self, species, x, y, generation=0, energy=65.):
        i = self.next_id
        self.next_id += 1
        self.agents[i] = Individual(i,species,x,y,int(self.rng.integers(4)),energy=energy,generation=generation)
        return i

    def observe(self):
        c = self.config
        planes = np.zeros((4,c.height+6,c.width+6),np.float32)
        planes[1] = 1  # Outside field is impassable.
        planes[0,3:-3,3:-3] = self.food
        planes[1,3:-3,3:-3] = self.obstacles
        for a in self.agents.values():
            planes[2+a.species,a.y+3,a.x+3] = 1
        obs = {}
        for i,a in self.agents.items():
            patch = planes[:,a.y:a.y+7,a.x:a.x+7].copy()
            patch[2+a.species,3,3] = 0
            stats = [a.energy/100,a.health/100,min(a.age/c.max_age,1),a.cooldown/80]
            heading = [float(a.heading==d) for d in range(4)]
            obs[i] = np.concatenate([patch.ravel(),stats,heading]).astype(np.float32)
        return obs

    def step(self, actions):
        c = self.config
        ids = list(self.agents)
        rewards = {i: .002 for i in ids}
        occupied = {(a.x,a.y):i for i,a in self.agents.items()}
        self.rng.shuffle(ids)
        for i in ids:
            if i not in self.agents:
                continue
            a = self.agents[i]
            action = int(actions.get(i,5))
            if not 0 <= action < 7:
                raise ValueError('Unknown action')
            a.age += 1
            a.cooldown = max(0,a.cooldown-1)
            a.energy -= .35 if a.species == 0 else .45
            dx,dy = DIRECTIONS[a.heading]
            tx,ty = a.x+dx,a.y+dy
            valid = 0 <= tx < c.width and 0 <= ty < c.height and not self.obstacles[ty,tx]
            if action == 0:
                a.energy -= .12
                if valid and (tx,ty) not in occupied:
                    occupied.pop((a.x,a.y),None)
                    a.x,a.y = tx,ty
                    occupied[(tx,ty)] = i
            elif action in (1,2):
                a.heading = (a.heading + (-1 if action==1 else 1))%4
            elif action == 3 and a.species == 0:
                # Food in current or forward cell; paid only on actual consumption.
                for x,y in [(a.x,a.y),(tx,ty)]:
                    if 0 <= x < c.width and 0 <= y < c.height and self.food[y,x] and a.energy < 90:
                        gain = min(22,100-a.energy)
                        a.energy += gain
                        self.food[y,x] = False
                        rewards[i] += gain/22
                        self.counts['food_consumed'] += 1
                        break
            elif action == 4:
                a.energy -= .25
                victim = self.agents.get(occupied.get((tx,ty))) if valid else None
                if a.species == 1 and victim is not None and victim.species == 0:
                    victim.health -= 40
                    if victim.health <= 0:
                        gain = min(50,100-a.energy)
                        a.energy += gain
                        rewards[i] += gain/25
                        self.counts['kills'] += 1
                        if victim.id in rewards:
                            rewards[victim.id] -= 1
                        self._death(victim,occupied)
            elif action == 5:
                a.energy += .08  # Still net energy loss; resting cannot create energy.
            elif action == 6 and a.age >= 60 and a.energy >= 80 and a.cooldown == 0 and len(self.agents)<c.max_population:
                choices = [(a.x+x,a.y+y) for x,y in DIRECTIONS]
                self.rng.shuffle(choices)
                for x,y in choices:
                    if 0<=x<c.width and 0<=y<c.height and not self.obstacles[y,x] and (x,y) not in occupied:
                        child = self._birth(a.species,x,y,a.generation+1,30.)
                        occupied[(x,y)] = child
                        a.energy -= 40  # Child gets less energy than parent spends.
                        a.cooldown = 80
                        rewards[i] += 1.5
                        self.counts['births'] += 1
                        break
            if a.energy <= 0:
                a.health -= 8
                a.energy = 0
            if a.health <= 0 or a.age >= c.max_age:
                rewards[i] -= 1
                self._death(a,occupied)
            a.total_reward += rewards[i]
        self.food |= (self.rng.random(self.food.shape)<c.food_rate) & ~self.obstacles
        self.tick += 1
        self.reward_sum += sum(rewards.values())
        self.transitions += len(rewards)
        terminated = {i:i not in self.agents for i in rewards}
        return self.observe(),rewards,terminated,self.metrics()

    def _death(self,a,occupied):
        self.counts['deaths'] += 1
        self.counts['death_age_sum'] += a.age
        occupied.pop((a.x,a.y),None)
        del self.agents[a.id]

    def metrics(self):
        return dict(tick=self.tick,population=[sum(a.species==s for a in self.agents.values()) for s in (0,1)],
                    mean_lifetime=self.counts['death_age_sum']/max(1,self.counts['deaths']),
                    mean_alive_age=float(np.mean([a.age for a in self.agents.values()])) if self.agents else 0,
                    mean_reward=self.reward_sum/max(1,self.transitions),transitions=self.transitions,**self.counts)

    def snapshot(self):
        return dict(config=asdict(self.config),agents=[asdict(a) for a in self.agents.values()],
                    food=np.argwhere(self.food).tolist(),obstacles=np.argwhere(self.obstacles).tolist(),metrics=self.metrics())

    def state_dict(self):
        return copy.deepcopy(dict(config=asdict(self.config),agents=self.agents,next_id=self.next_id,
             food=self.food,obstacles=self.obstacles,tick=self.tick,counts=self.counts,
             reward_sum=self.reward_sum,transitions=self.transitions,rng=self.rng.bit_generator.state))

    def load_state_dict(self,state):
        s = copy.deepcopy(state)
        self.config = Config(**s.pop('config'))
        rng = s.pop('rng')
        self.__dict__.update(s)
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = rng
