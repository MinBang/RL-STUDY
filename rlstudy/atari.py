"""아타리 게임을 강화학습 환경으로 쓰기: Gymnasium + ALE(Arcade Learning Environment).

MFEC 논문(그리고 DQN)이 쓴 전처리를 그대로 따릅니다. episodic-control 저장소의 src/envs/atari.py를
이 강의에 필요한 만큼만 줄인 것입니다.

* 화면은 흑백(grayscale) 210×160 픽셀
* 한 행동을 4프레임 동안 되풀이하고(frame skip) 그 사이 보상을 더한다
* 관측 = 마지막 두 프레임의 픽셀별 최댓값(깜빡이는 물체를 놓치지 않으려고)을 84×84로 줄인 것
* 새 게임은 0~30번의 '아무것도 안 하기(NOOP)'로 시작해, 매번 조금씩 다른 상황에서 출발한다
* life_loss_ends_episode=True면 목숨 하나를 잃을 때 에피소드를 끝낸다(게임은 다음 reset에서 이어 간다)

필요한 꾸러미: pip install "gymnasium>=1.0" "ale-py>=0.10"  (게임 ROM은 ale-py에 들어 있다)
"""
import numpy as np
from PIL import Image


def make_raw_env(game="MsPacman", seed=0):
    """전처리 없는 Gymnasium 환경(흑백 화면, 프레임 하나씩)."""
    import gymnasium as gym
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make(f"ALE/{game}-v5", obs_type="grayscale", frameskip=1, repeat_action_probability=0.0,
                   full_action_space=False)
    env.reset(seed=seed)
    return env


def resize84(frame, size=84):
    return np.asarray(Image.fromarray(np.asarray(frame, dtype=np.uint8)).resize((size, size), Image.BILINEAR))


class AtariEnv:
    """reset() -> 관측, step(a) -> (관측, 보상, 끝났나, 정보). 관측은 84×84 uint8."""

    def __init__(self, game="MsPacman", frame_skip=4, noop_max=30, life_loss_ends_episode=True, seed=0):
        self.env = make_raw_env(game, seed)
        self.ale = self.env.unwrapped.ale
        self.actions = self.env.unwrapped.get_action_meanings()
        self.num_actions = len(self.actions)
        self.frame_skip, self.noop_max = frame_skip, noop_max
        self.life_loss_ends_episode = life_loss_ends_episode
        self.rng = np.random.default_rng(seed)
        h, w = self.ale.getScreenDims()
        self.frames = np.zeros((2, h, w), np.uint8)
        self.n_frames = 0
        self.need_new_game = True
        self.lives = 0
        self.game_score = 0.0

    def _frame(self, a):
        obs, r, term, trunc, _ = self.env.step(a)
        self.frames[self.n_frames % 2] = obs
        self.n_frames += 1
        return r, term, trunc

    def observe(self):
        return resize84(self.frames.max(0))

    def reset(self):
        if self.need_new_game:
            self.env.reset()
            for _ in range(int(self.rng.integers(0, self.noop_max + 1))):
                _, term, trunc = self._frame(0)
                if term or trunc:          # 드물지만 아무것도 안 하는 사이에 게임이 끝나면 다시 시작한다
                    self.env.reset()
            self.need_new_game = False
            self.game_score = 0.0
        for _ in range(2):
            self._frame(0)
        self.lives = self.ale.lives()
        return self.observe()

    def step(self, a):
        total, term, trunc = 0.0, False, False
        for _ in range(self.frame_skip):
            r, term, trunc = self._frame(a)
            total += r
            if term or trunc:
                break
        lives = self.ale.lives()
        life_lost = lives < self.lives
        self.lives = lives
        self.game_score += total
        game_over = bool(term or trunc)
        self.need_new_game = game_over
        done = game_over or (life_lost and self.life_loss_ends_episode)
        return self.observe(), total, done, {"life_lost": life_lost, "game_over": game_over,
                                             "game_score": self.game_score}
