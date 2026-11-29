"""Built-in tabletop object catalogue.

The object key is used only to select a MuJoCo scene and to identify the body
for contact evaluation. Perception and grasp generation never read its pose or
geometry from the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ObjectProfile:
    """提示词对应的仿真物体及物体级抓取先验。

    ``grasp_fraction`` 表示优先夹取物体高度区间中的相对位置；
    ``grasp_yaw`` 用于指定几何上稳定的闭合方向；
    ``release_at_clearance`` 表示在筐上方主动松爪，适用于高窄物体。
    """

    # 文件内和 --object 使用的稳定键名。
    key: str
    # MuJoCo free body 名称，用于接触检测和最终位姿评估。
    body: str
    # 该物体所在的场景 XML。
    scene: Path
    # 省略用户提示词时使用的默认文本。
    prompt: str
    # 人类可读的物体形状说明。
    description: str
    # 抓取点相对物体底部到顶部高度区间的偏好位置。
    grasp_fraction: float = .20
    # 固定闭合轴 yaw；None 表示由点云横截面自动搜索。
    grasp_yaw: float | None = None
    # 是否在筐中心正上方直接松爪。
    release_at_clearance: bool = False


OBJECTS = {
    # 只有这里负责“提示词 -> 评估 body”的映射；感知与抓取模型不读取仿真位姿。
    # 原始方块场景，保留经典抓取和颜色诊断基线。
    "blue_cube": ObjectProfile(
        "blue_cube", "blue_cube", ROOT / "assets/scene.xml",
        "blue cube", "Original 4 cm cube baseline", .50, 0.0,
    ),
    # 石块优先沿 Y 轴闭合，使夹爪落在隐藏的竖直腰面上。
    "rock": ObjectProfile(
        "rock", "rock", ROOT / "assets/irregular_scene.xml",
        "green rock", "Flat irregular pebble", .20, 1.5707963267948966,
    ),
    # 齿轮优先抓盘面中低位，避开顶部齿隙造成的不连续接触。
    "gear": ObjectProfile(
        "gear", "gear", ROOT / "assets/irregular_scene.xml",
        "purple gear", "Cylindrical gear with radial teeth", .20, 0.0,
    ),
    # 梨形物抓窄颈，并到筐上方主动释放。
    "pear": ObjectProfile(
        "pear", "pear", ROOT / "assets/irregular_scene.xml",
        "red toy", "Pear-shaped asymmetric body", .70, 0.0,
        release_at_clearance=True,
    ),
    # 内部沿用 hammer 名称，实际外形和用户提示均为 L 形手柄。
    "hammer": ObjectProfile(
        "hammer", "hammer", ROOT / "assets/irregular_scene.xml",
        "blue L-shaped handle", "Long off-centre L-shaped body", .05, 1.5707963267948966,
    ),
    # 窄颈瓶抓上部，避开最大直径瓶身对夹爪的碰撞。
    "bottle": ObjectProfile(
        "bottle", "bottle", ROOT / "assets/irregular_scene.xml",
        "yellow small bottle", "Round bottle with a narrow neck", .75, 0.0,
    ),
}


def object_profile(key: str) -> ObjectProfile:
    # 按稳定键取完整配置。
    try:
        return OBJECTS[key]
    except KeyError as error:
        # 非法键时列出所有可用对象。
        choices = ", ".join(sorted(OBJECTS))
        raise ValueError(f"Unknown object {key!r}; choose one of: {choices}") from error


_PROMPT_KEYWORDS = {
    # 关键词仅用于选择评估 body，不改变实际发送给 SAM 3 的原文。
    "blue_cube": ("blue cube", "cube"),
    "rock": ("rock", "stone"),
    "gear": ("gear", "cog"),
    "pear": ("pear", "red toy"),
    "hammer": ("hammer", "l-shaped", "l shaped", "handle"),
    "bottle": ("bottle",),
}


def infer_object_from_prompt(prompt: str) -> str | None:
    """Map a built-in SAM 3 prompt to its simulation evaluation body."""
    # 统一大小写、下划线写法和多余空白。
    text = " ".join(prompt.lower().replace("_", "-").split())
    # 允许用户输入自然短句；匹配多个别名时选最长的具体关键词。
    matches = [
        (keyword, key)
        for key, keywords in _PROMPT_KEYWORDS.items()
        for keyword in keywords
        if keyword in text
    ]
    # 没有命中任何物体别名时返回空结果，由 CLI 给出错误。
    if not matches:
        return None
    # 多个关键词同时出现时，优先使用最长的具体词。
    return max(matches, key=lambda item: len(item[0]))[1]
