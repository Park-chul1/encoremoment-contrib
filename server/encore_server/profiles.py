"""The two versions of the app, each with its models, levels and face rules (``--profile``).

``server``  for a GPU host: fine-tuned AST for sound, YuNet and the fine-tuned ConvNeXt for faces
``device``  for the user's own computer: fine-tuned YAMNet, MediaPipe and the fine-tuned network

Both detect the same five reactions by the same rules: a reaction opens on strong sound alone, or on weaker sound
together with its face score. A smiling face (``laugh``) supports laughter, cheering and applause, a startled face
(``startled``) scream and gasp. A face never opens a reaction alone, and without a face model sound decides.

How the levels were chosen, what they find and how to run both is in docs/app-versions.md. The model files are not in
the repository; server/tools/model_folder.py puts them together.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .detector import DetectorConfig
from .fusion import TabRules

# The face score that supports a reaction, and how many hops of sound and face together it takes. A scream or gasp
# is over within a second, so one hop must do.
FACES = {"laughter": ("laugh", 3), "scream": ("startled", 1), "gasp": ("startled", 1),
         "cheering": ("laugh", 3), "applause": ("laugh", 3)}


@dataclass(frozen=True)
class Profile:
    name: str
    audio: str  # the sound model: "ast" or "yamnet"
    face: str  # the face model (vision.FaceWorker)
    levels: dict[str, tuple[float, float]]  # reaction -> sound alone, sound with a face
    face_levels: dict[str, float]
    files: dict[str, str | None]  # in the model folder -> SHA-256 (of a folder: models.sha256_tree)

    @property
    def config(self) -> DetectorConfig:
        """Sound alone, as without a face model."""
        return DetectorConfig(name=f"{self.name}-v1", trigger={r: strong for r, (strong, _) in self.levels.items()})

    def rules(self, quiet_ms: int = TabRules.quiet_ms) -> dict[str, TabRules]:
        return {r: TabRules(strong_audio=strong, assisted_audio=assisted, face=FACES[r][0],
                            face_level=self.face_levels[FACES[r][0]], equivalent_hops=FACES[r][1], quiet_ms=quiet_ms)
                for r, (strong, assisted) in self.levels.items()}

    def check(self, folder: Path) -> None:
        """Raise ValueError unless ``folder`` holds exactly these model files."""
        from .models import sha256_file, sha256_tree

        for name, digest in self.files.items():
            path = Path(folder) / name
            if not path.exists():
                raise ValueError(f"{path} is missing (see server/tools/model_folder.py)")
            found = sha256_tree(path) if path.is_dir() else sha256_file(path)
            if digest and found != digest:
                raise ValueError(f"{path}: SHA-256 {found}, expected {digest}")

    def load(self, folder, *, ast_python=None, ast_device="auto", face_python=None, face_device=None):
        """The sound model, and the face model or None without ``face_python``.

        ``face_device``: auto, cuda or cpu for ConvNeXt (``server``); None leaves the worker's default (auto)."""
        from .models import AstModel, YamnetModel
        from .vision import FaceWorker

        folder = Path(folder)
        self.check(folder)
        if self.audio == "ast":
            sound = AstModel(ast_python, folder / "ast", folder / "ast-lora.safetensors", ast_device)
        else:
            sound = YamnetModel(handle=str(folder / "yamnet-head"), name="yamnet-finetuned")
        if not face_python:
            return sound, None
        files = {"convnext": ("yunet.onnx", "convnext.onnx"), "network": ("face_landmarker.task", "mediapipe-head.json")}
        try:
            options = {"device": face_device} if self.face == "convnext" else {}
            return sound, FaceWorker(face_python, *(folder / f for f in files[self.face]), kind=self.face, **options)
        except BaseException:
            close(sound)
            raise


def close(model) -> None:
    """Stop a model that runs in its own process."""
    if hasattr(model, "close"):
        model.close()


SERVER = Profile(
    "server", "ast", "convnext",
    levels={"laughter": (.85, .6), "scream": (.7, .35), "gasp": (.7, .5), "cheering": (.7, .45), "applause": (.925, .85)},
    face_levels={"laugh": .42, "startled": .5},
    files={"ast/config.json": None,
           "ast/preprocessor_config.json": None,
           "ast/model.safetensors": "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d",
           "ast-lora.safetensors": "8926c41c5a2e8ddba5a4a576ea7d9e59ae10ae55b8b9fd54b0d75393b785bd90",
           "yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
           "convnext.onnx": "3142c67ba59492f24cc93b2e510db544a47f37a7fc34df85bdb1f47ce02da8b3"})
DEVICE = Profile(
    "device", "yamnet", "network",
    levels={"laughter": (.85, .8), "scream": (.85, .7), "gasp": (.6, .4), "cheering": (.7, .5), "applause": (.9, .8)},
    face_levels={"laugh": .795, "startled": .51},
    files={"yamnet-head": "1068ab4bbaac638f3b1ab93300fb31d644948c8091d6e0ef0b3dd238dc5635a7",
           "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
           "mediapipe-head.json": "06178e2304cb21ac6bc29baba4ee4e5e29fbc5825c9242456b70812569bf907d"})
PROFILES = {p.name: p for p in (SERVER, DEVICE)}


def single(quiet_ms: int = TabRules.quiet_ms, face_level: float = TabRules.face_level) -> dict[str, TabRules]:
    """The rules without a profile: a smile supports laughter (detector-v3 decides the rest)."""
    return {"laughter": replace(TabRules(), quiet_ms=quiet_ms, face_level=face_level)}
