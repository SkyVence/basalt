"""The settings POST /v1/settings changes while the server runs: their names, their values, and the engine words they become."""
from __future__ import annotations

import os

from serve import flag_table
from serve.api.speed import speed_value
from serve.config import ENGINE_FLAGS, RUNNING_MAX, check_engine_values, engine_groups
from serve.engine.flags import flag_value
from serve.engine.modelfile import ModelFile, cache_dir, chat_identity, with_conversation_dir

SERVER_NOW = ("speed-limit", "slots-in-use")            # the server's own, for the next request
ENGINE_NOW = ("beside-chunk-tokens", "beside-decode-percent", "conversation-idle-seconds")   # the engine's SET line takes them
RELOAD = ("model", "max-running", "max-context", "kv", "drafter", "vram-reserve-mib", "conversation-cache-mib",
          "conversation-cache-disk-mib")                 # what an engine is sized by at its start
NAMES = (*SERVER_NOW, *ENGINE_NOW, *RELOAD)
WORDS = frozenset({"model", "kv", "drafter"})            # their value is a word; every other engine setting's is a whole number
LEAST = {"slots-in-use": 1, "max-running": 1, "max-context": 1}


def checked(name: str, value):
    """`value` as setting `name` takes it, None for its default; ValueError names the setting."""
    if name not in NAMES:
        raise ValueError(f"{name}: not a setting of a running server; there are {', '.join(NAMES)}")
    if name == "speed-limit":
        return speed_value(name, 0 if value is None else value)
    if value is None:
        if name in ENGINE_NOW or name == "model":
            raise ValueError(f"{name}: needs a value")
        return None
    if name in WORDS:
        if not isinstance(value, str) or not value.strip() or value.startswith("-") or not value.isprintable():
            raise ValueError(f"{name}: a {'path' if name == 'model' else 'name'}, as a string")
        return os.path.abspath(value) if name == "model" else value
    least = LEAST.get(name, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name}: a whole number of {least} or more")
    if name == "max-running" and value > RUNNING_MAX:
        raise ValueError(f"{name}: at most {RUNNING_MAX}")
    return value


def takes(name: str, arch: str | None) -> bool:
    """Whether an engine of model family `arch` has the setting; an unknown family is not second-guessed."""
    facts = flag_table.facts(ENGINE_FLAGS[name])
    return arch is None or (arch in facts.get("models", (arch,)) and arch not in facts.get("except", ()))


def value_of(args: list[str], name: str):
    """What `args` give the setting: a number, a word, or None where they leave it to the engine."""
    word = flag_value(args, "--" + name)
    return word if word is None or name in WORDS or not word.lstrip("-").isdigit() else int(word)


def _own_dir(args: list[str]) -> str | None:
    """The conversation directory the server itself gives these args' model, when they name it."""
    named, path = flag_value(args, "--conversation-cache-dir"), flag_value(args, "--model")
    if not named or not path:
        return None
    return named if named == str(cache_dir(ModelFile(path)) / "conversations") else None


def changed_args(args: list[str], changes: dict) -> list[str]:
    """`args` with `changes`; a None drops the flag. The server's own conversation directory follows the model file and the
    disk budget, one named in the settings stays."""
    disk = {"model", "conversation-cache-disk-mib"} & changes.keys()
    gone = {"--" + name for name in changes} | ({"--conversation-cache-dir"} if disk and _own_dir(args) else set())
    words = [w for group in engine_groups(args) if group[0] not in gone for w in group]
    for name, value in changes.items():
        if value is not None:
            words += ["--" + name, str(value)]
    if disk and value_of(words, "conversation-cache-disk-mib"):
        words = with_conversation_dir(words, cache_dir(ModelFile(flag_value(words, "--model"))))
    return words


def differing(args: list[str], changes: dict) -> dict:
    """The changes that are not what `args` say already."""
    return {name: value for name, value in changes.items() if value_of(args, name) != value}


def check_args(args: list[str]) -> None:
    """ValueError for a whole number the engine would refuse."""
    for group in engine_groups(args):
        check_engine_values(group, "settings")


def check_model_file(old: str, new: str, vision: bool) -> None:
    """ValueError unless `new` is the same model as `old` in another file: this server's tokenizer, chat template and reply
    parser were built from the old one, and its clients know the model by its name."""
    try:
        was, now = chat_identity(ModelFile(old)), chat_identity(ModelFile(new))
    except (OSError, KeyError, ValueError) as e:
        raise ValueError(f"model: {e}") from None
    if not vision:
        was.pop("vision"), now.pop("vision")
    other = [k for k in was if was[k] != now[k]]
    if other:
        raise ValueError(f"model: {os.path.basename(new)} is another model ({', '.join(other)} differ): give it an entry of its "
                         "own in the config file")
