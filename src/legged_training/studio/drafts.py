"""In-memory round-trip YAML drafts, snapshots and explicit catalog saves."""
from __future__ import annotations

import math
import json
from pathlib import Path

from .config_store import ConfigStore, ConfigError
from .experiment_builder import ExperimentBuilder
from legged_training.contracts import contract_for

GROUPS = {"experiment":"experiments", "robot":"robots", "runtime":"controllers",
          "scenario":"scenarios", "agent":"agents"}
SELECTORS = {"robot":"robot", "runtime":"controller", "scenario":"scenario", "agent":"agent"}


def selector(data, key):
    section = data.get(SELECTORS[key], {})
    return Path(str(section.get("config", section.get("name", section.get("mode", ""))))).stem


def validate_agent(agent, n):
    def positive_int(value, label):
        if type(value) is not int or value <= 0:
            raise ConfigError(f"{label} debe ser un entero positivo")
        return value
    steps = positive_int(agent["num_steps_per_env"], "Steps per env")
    alg = agent["algorithm"]
    batches = positive_int(alg["num_mini_batches"], "Minibatches")
    epochs = positive_int(alg["num_learning_epochs"], "Learning epochs")
    positive_int(agent["save_interval"], "Save interval")
    if n * steps % batches:
        raise ConfigError("Las transiciones del rollout deben ser divisibles por los minibatches")
    for key in ("actor_hidden_dims", "critic_hidden_dims"):
        dims = agent["policy"][key]
        if not isinstance(dims, list) or not dims:
            raise ConfigError(f"{key} debe ser una lista de capas")
        for dim in dims:
            positive_int(dim, key)
    for key in ("learning_rate", "max_grad_norm"):
        if not math.isfinite(float(alg[key])) or float(alg[key]) <= 0:
            raise ConfigError(f"{key} debe ser positivo")
    for key in ("gamma", "lam"):
        if not 0 <= float(alg[key]) <= 1:
            raise ConfigError(f"{key} debe estar entre 0 y 1")
    return steps, batches, epochs


class ExperimentDraft:
    def __init__(self, store: ConfigStore, name: str):
        self.store = store
        self.builder = ExperimentBuilder(store.root)
        self.names = {"experiment": name}
        self.original = {"experiment": store.read("experiments", name)}
        self.texts = dict(self.original)
        data = self.data("experiment")
        for key in SELECTORS:
            self.select(key, selector(data, key))
        # Preserve inline scenario overrides of the chosen template.
        inline = {k:v for k,v in data["scenario"].items() if k not in {"name","config"}}
        if inline:
            self.patch("scenario", inline)
        self.baseline = dict(self.texts)
        self.baseline_names = dict(self.names)

    def select(self, key, name):
        text = self.store.read(GROUPS[key], name)
        self.names[key] = name
        self.original[key] = text
        self.texts[key] = text

    def data(self, key):
        return self.store.validate(self.texts[key])

    def patch(self, key, values):
        self.texts[key] = self.store.patch_text(self.texts[key], values)

    @property
    def dirty(self):
        return self.texts != self.baseline or self.names != self.baseline_names

    def documents(self, name=None, names=None):
        names = names or self.names
        docs = dict(self.texts)
        # Selectors are managed centrally; all other raw YAML fields survive.
        docs["experiment"] = self.store.patch_text(docs["experiment"], {
            "experiment.name": name or self.names["experiment"],
            "robot": {"name": self.data("robot")["name"], "config": names["robot"]},
            "controller": {"mode": self.data("runtime")["locomotion"]["control_mode"], "config": names["runtime"]},
            "scenario": {"name": self.data("scenario")["name"], "config": names["scenario"]},
            "agent.config": names["agent"],
        })
        return docs

    def summary(self):
        cfg, agent = self.data("experiment"), self.data("agent")
        sim = cfg["simulation"]
        n, it = int(sim["num_envs"]), int(cfg["agent"]["max_iterations"])
        hz, physics = float(cfg["policy"]["frequency_hz"]), float(sim["physics_hz"])
        if type(sim["num_envs"]) is not int or type(cfg["agent"]["max_iterations"]) is not int or n <= 0 or it <= 0 or not all(math.isfinite(v) and v>0 for v in (hz, physics, float(sim["episode_length_s"]))):
            raise ConfigError("Entornos, iteraciones, frecuencias y duración deben ser positivos")
        steps, batches, epochs = validate_agent(agent, n)
        contract = contract_for(cfg)
        layers = [contract["total_dim"], *agent["policy"]["actor_hidden_dims"], contract["action_dim"]]
        return {"Entornos":n, "Iteraciones":it, "Observaciones":contract["total_dim"],
                "Acciones":contract["action_dim"], "Decimación":physics/hz,
                "Pasos por episodio":round(float(sim["episode_length_s"])*hz),
                "Transiciones / iteración":n*steps, "Transiciones totales":n*steps*it,
                "Minibatch":n*steps//batches, "Updates PPO / iteración":epochs*batches,
                "Updates PPO totales":epochs*batches*it, "Tiempo simulado / entorno (min)":round(it*steps/hz/60,2),
                "Parámetros actor (MLP)":sum((a+1)*b for a,b in zip(layers,layers[1:]))}

    def build(self, *, preview=False, mode="train", smoke_envs=1, recipe_name=None):
        scenario = self.data("scenario")
        for key in ("vx_range", "vy_range", "wz_range"):
            values = scenario[key]
            if not isinstance(values, list) or len(values)!=2 or not all(math.isfinite(float(v)) for v in values) or float(values[0])>float(values[1]):
                raise ConfigError(f"Rango inválido: {key}")
        for key in ("resample_s", "friction", "contact_force_threshold_n"):
            if not math.isfinite(float(scenario[key])) or float(scenario[key])<=0:
                raise ConfigError(f"{key} debe ser positivo")
        if float(scenario["friction"])>5:
            raise ConfigError("Fricción fuera del rango (0,5]")
        docs = self.documents()
        if mode in {"play", "smoke", "evaluate"}:
            docs["experiment"] = self.store.patch_text(docs["experiment"], {
                "simulation.num_envs": 1 if mode=="play" else int(smoke_envs)})
        if mode in {"train","finetune"}:
            self.summary()
        return self.builder.create(experiment=self.names["experiment"], robot=self.names["robot"],
            controller=self.names["runtime"], scenario=self.names["scenario"], agent=self.names["agent"],
            documents=docs, preview=preview, recipe_name=recipe_name)

    def check_finetune(self, source):
        source = Path(source)
        old = json.loads((source / "experiment.json").read_text())
        old_agent = self.store.validate((source / "configs/agent.yaml").read_text())
        new, agent = self.data("experiment"), self.data("agent")
        if contract_for(old) != contract_for(new) or old["robot"]["name"] != self.data("robot")["name"]:
            raise ConfigError("Fine-tuning exige el mismo robot y contrato de observaciones")
        for key in ("actor_hidden_dims", "critic_hidden_dims", "activation",
                    "actor_obs_normalization", "critic_obs_normalization"):
            if old_agent["policy"].get(key) != agent["policy"].get(key):
                raise ConfigError(f"Fine-tuning incompatible: {key}")

    @classmethod
    def from_snapshot(cls, store, run):
        """Restore effective parameters without altering the source run."""
        from legged_training.run_management import checked_run
        run = checked_run(run, store.root)
        meta = json.loads((run / "experiment.json").read_text())
        available = store.names("experiments")
        if not available:
            raise ConfigError("Se necesita al menos una plantilla de experimento")
        draft = None
        for name in available:
            try:
                draft=cls(store,name)
                break
            except (OSError,ValueError,KeyError,TypeError):
                continue
        if draft is None:
            raise ConfigError("No hay plantilla válida para restaurar el snapshot")
        for key in SELECTORS:
            text = (run / "configs" / f"{key}.yaml").read_text()
            store.validate(text)
            draft.texts[key] = text
        # Effective JSON includes CLI overrides, unlike the original YAML.
        import yaml
        draft.texts["experiment"] = yaml.safe_dump(meta, sort_keys=False)
        # Scenario snapshot may include inline overrides.
        scenario = {k:v for k,v in meta["scenario"].items() if k != "config"}
        draft.patch("scenario", scenario)
        return draft

    def save(self, new_name=None, *, shared=False):
        self.build(preview=True)
        names = dict(self.names)
        if new_name:
            self.store.path("experiments", new_name, must_exist=False)
            names["experiment"] = new_name
        # Local edits never overwrite a library resource by default. Reuse
        # the same private component on subsequent saves, not numbered versions.
        for key in SELECTORS:
            owned=(self.names[key] in self.store.private_names(GROUPS[key]) or
                   self.names[key]==f"{self.names['experiment']}_{key}")
            if new_name and self.names[key] not in self.store.names(GROUPS[key]):
                owned=True
            if self.texts[key] == self.original[key] and not (new_name and owned):
                continue
            if new_name:
                names[key] = f"{new_name}_{key}"
            elif not shared:
                private = f"{names['experiment']}_{key}"
                if names[key] != private:
                    names[key] = private
        docs = self.documents(new_name, names)
        pending = []
        for key, text in docs.items():
            target = names[key]
            create = target != self.names[key]
            if new_name and key == "experiment":
                create = True
            if new_name and not create:
                continue
            if not create:
                original = self.store.read(GROUPS[key], target)
                if original != self.original[key]:
                    raise ConfigError(f"{GROUPS[key]}/{target} cambió fuera del editor")
                if key != "experiment" and text == original:
                    continue
            else:
                if self.store.path(GROUPS[key], target, must_exist=False).exists():
                    if new_name or key=="experiment" or self.store.component_references(GROUPS[key],target)-{self.names["experiment"]}:
                        raise ConfigError(f"Ya existe {GROUPS[key]}/{target}; selecciona ese recurso o elige otro nombre")
                    original=self.store.read(GROUPS[key],target)
                    create=False
                else:
                    original = None
            pending.append((key,target,text,create,original))
        # Write components first; publish experiment selector last.
        pending.sort(key=lambda x:x[0]=="experiment")
        done=[]
        try:
            for key,target,text,create,original in pending:
                self.store.write(GROUPS[key],target,text,create=create)
                done.append((key,target,original))
        except Exception:
            for key,target,original in reversed(done):
                if original is None:
                    self.store.remove(GROUPS[key],target)
                else:
                    self.store.write(GROUPS[key],target,original)
            raise
        return names["experiment"]

    def compare(self, other):
        def flat(value, prefix=""):
            if isinstance(value,dict):
                return {k:v for key,item in value.items() for k,v in flat(item,prefix+"."+key if prefix else key).items()}
            return {prefix:value}
        a={};b={}
        for key in GROUPS:
            a.update(flat(self.data(key),key))
            b.update(flat(other.data(key),key))
        return [(k,a.get(k),b.get(k)) for k in sorted(a.keys()|b.keys()) if a.get(k)!=b.get(k)]
