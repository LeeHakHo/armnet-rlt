"""Run the RLT learner and cache builders on this machine's GPU."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shutil
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from armnet_rlt.resources import (
    GREEN_BUTTON_CHECKPOINT,
    GREEN_BUTTON_CONFIG,
    GREEN_BUTTON_DATASET,
    GREEN_BUTTON_PROMPT,
    LEARNER_PORT,
    MULTITASK_CHECKPOINT,
    MULTITASK_CONFIG,
    MULTITASK_DATASET,
    local_data_root,
    local_rendezvous_path,
    policy_rendezvous_key,
    rendezvous_key,
    task_paths,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TLS_SERVER_NAME = "armnet-rlt-learner"
NORM_STATS_FILES = ("norm_stats.json", "norm_stats_actions_per_timestep.json")
CHECKPOINT_REPOS = {
    GREEN_BUTTON_CONFIG: GREEN_BUTTON_CHECKPOINT,
    MULTITASK_CONFIG: MULTITASK_CHECKPOINT,
}


def _load_env() -> None:
    """Read ``.env`` when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        return
    load_dotenv(PROJECT_ROOT / ".env")


def _select_gpu(gpu: str) -> None:
    # Set the GPU and JAX memory environment variables.
    if gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _config(args: argparse.Namespace, **overrides: Any):
    from armnet_rlt.learner_config import learner_config

    return learner_config(
        data_root=local_data_root(),
        embodiment=args.embodiment,
        config_name=args.config_name,
        run_id=args.run_id,
        **overrides,
    )


def ensure_norm_stats(config_name: str, checkpoint_repo: str = "") -> Path:
    """Fetch the checkpoint's normalization files when they are missing."""
    _cache, assets_dir, _output = task_paths(config_name, local_data_root())
    target = Path(assets_dir)
    if all((target / name).is_file() for name in NORM_STATS_FILES):
        return target
    repo = checkpoint_repo or CHECKPOINT_REPOS.get(config_name)
    if not repo:
        raise FileNotFoundError(
            f"{target} has no normalization stats and {config_name!r} has no "
            "known checkpoint; pass --checkpoint-repo"
        )
    from huggingface_hub import hf_hub_download

    target.mkdir(parents=True, exist_ok=True)
    for name in NORM_STATS_FILES:
        shutil.copy2(hf_hub_download(repo, f"assets/{name}"), target / name)
    print(f"[RLT local] normalization stats from {repo} -> {target}", flush=True)
    return target


def ensure_tls_certificate(directory: Path) -> tuple[Path, Path]:
    """Create a self-signed certificate and key, or return the existing pair."""
    certificate, key = directory / "learner.crt", directory / "learner.key"
    if certificate.is_file() and key.is_file():
        return certificate, key
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-days", "365",
            "-subj", f"/CN={TLS_SERVER_NAME}",
            "-addext", f"subjectAltName=DNS:{TLS_SERVER_NAME}",
            "-keyout", str(key),
            "-out", str(certificate),
        ],
        check=True,
        capture_output=True,
    )
    key.chmod(0o600)
    return certificate, key


@contextlib.contextmanager
def ngrok_tunnel(
    port: int, *, tcp: bool = False, timeout_s: float = 30.0
) -> Iterator[tuple[str, int]]:
    """Expose ``port`` through ngrok; yields the public host and port."""
    scheme = "tcp://" if tcp else "https://"
    command = (
        ["ngrok", "tcp", str(port)]
        if tcp
        else ["ngrok", "http", str(port), "--upstream-protocol", "http2"]
    )
    process = subprocess.Popen(
        [*command, "--log", "stdout", "--log-format", "json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    found: list[str] = []
    errors: list[str] = []
    ready = threading.Event()

    def watch() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                errors.append(line.strip())
                continue
            url = str(event.get("url", ""))
            if url.startswith(scheme) and not found:
                found.append(url)
                ready.set()
            if event.get("lvl") in {"eror", "crit"}:
                errors.append(str(event.get("err") or event.get("msg")))
        ready.set()

    threading.Thread(target=watch, daemon=True).start()
    try:
        ready.wait(timeout_s)
        if not found:
            detail = "; ".join(filter(None, errors[-3:])) or "no URL was reported"
            raise RuntimeError(
                f"ngrok did not open a tunnel: {detail}. Run "
                "`ngrok config add-authtoken <token>` first."
            )
        host, _, public_port = found[0].removeprefix(scheme).partition(":")
        yield host, int(public_port or 443)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def _edge_terminates_tls(args: argparse.Namespace) -> bool:
    """Whether TLS is terminated before this process, which then serves plaintext."""
    if args.public_endpoint:
        return bool(getattr(args, "public_endpoint_tls", False))
    return args.tunnel == "ngrok"


@contextlib.contextmanager
def _public_endpoint(args: argparse.Namespace) -> Iterator[tuple[str, int]]:
    if args.public_endpoint:
        host, _, port = args.public_endpoint.rpartition(":")
        if not host or not port.isdigit():
            raise SystemExit("--public-endpoint must be <host>:<port>")
        yield host, int(port)
    elif args.tunnel in {"ngrok", "ngrok-tcp"}:
        with ngrok_tunnel(args.port, tcp=args.tunnel == "ngrok-tcp") as endpoint:
            yield endpoint
    else:
        raise SystemExit(
            "--tunnel none needs --public-endpoint <host>:<port>, the address "
            "the Armnet cell reaches this learner at"
        )


def cmd_assets(args: argparse.Namespace) -> None:
    print(ensure_norm_stats(args.config_name, args.checkpoint_repo))


def cmd_cache(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    from armnet_rlt.cache_builder import build_task_cache

    presets = {
        "multitask": (MULTITASK_CONFIG, MULTITASK_CHECKPOINT, MULTITASK_DATASET, None),
        "green-button": (
            GREEN_BUTTON_CONFIG,
            GREEN_BUTTON_CHECKPOINT,
            GREEN_BUTTON_DATASET,
            GREEN_BUTTON_PROMPT,
        ),
    }
    config_name, checkpoint, dataset, prompt = presets[args.preset]
    config_name = args.config_name or config_name
    checkpoint = args.checkpoint or checkpoint
    dataset = args.dataset or dataset
    prompt = args.prompt or prompt
    build_task_cache(
        config_name=config_name,
        checkpoint_repo=checkpoint,
        dataset_repo=dataset,
        prompt=prompt,
        inference_batch_size=args.inference_batch_size,
        data_root=local_data_root(),
    )


def cmd_bc_cache(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    from armnet_rlt.cache_builder import build_rollout_cache, manifest_sources

    sources = manifest_sources(args.manifest)
    total = sum(len(entry["episodes"]) for entry in sources)
    print(f"[RLT bc] {len(sources)} datasets, {total} episodes -> {args.cache_name}")
    build_rollout_cache(
        sources=sources,
        data_root=local_data_root(),
        inference_batch_size=args.inference_batch_size,
        prompt=args.prompt,
        cache_name=args.cache_name,
        checkpoint_repo=args.checkpoint or MULTITASK_CHECKPOINT,
    )


def cmd_bc(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    from armnet_rlt.learner import run_bc_training
    from armnet_rlt.learner_config import resolve_init_checkpoint

    ensure_norm_stats(args.config_name, args.checkpoint_repo)
    cfg = _config(args, save_freq=args.save_freq)
    cfg.demo_cache_path = str(Path(cfg.demo_cache_path).with_name(args.cache_name))
    init_checkpoint = resolve_init_checkpoint(cfg, args.init_run_id, args.init_step)
    run_bc_training(
        cfg,
        steps=args.steps,
        wandb_project=args.wandb_project or None,
        init_checkpoint=init_checkpoint,
    )


def _learner_token() -> str:
    token = os.environ.get("RLT_LEARNER_AUTH_TOKEN", "")
    if not token:
        raise SystemExit(
            "RLT_LEARNER_AUTH_TOKEN is missing. Export it or put it in .env; it "
            "must equal the Armnet secret the actor is submitted with."
        )
    return token


@contextlib.contextmanager
def _serve(args: argparse.Namespace, cfg: Any, token: str) -> Iterator[None]:
    """Configure the gRPC transport and publish the rendezvous entry."""
    transport = cfg.actor_learner
    transport.learner_port = args.port
    transport.policy_parameters_push_frequency = args.push_interval_s
    transport.auth_token = token
    entry: dict[str, Any] = {
        "use_tls": True,
        "config_name": args.config_name,
        "run_id": args.run_id,
    }
    tls_cert = str(getattr(args, "tls_cert", "") or "")
    tls_key = str(getattr(args, "tls_key", "") or "")
    if bool(tls_cert) != bool(tls_key):
        raise SystemExit("--tls-cert and --tls-key must be given together")
    if _edge_terminates_tls(args):
        if tls_cert:
            raise SystemExit("--tls-cert serves TLS itself; drop --public-endpoint-tls")
        # Bind the cleartext port to localhost.
        transport.server_bind_host = "127.0.0.1"
        tls_label = "TLS at the edge"
    elif tls_cert:
        # Serve TLS with a certificate the cell already trusts.
        transport.server_bind_host = args.bind_host
        transport.tls_server_cert_path = tls_cert
        transport.tls_server_key_path = tls_key
        tls_label = f"TLS, {tls_cert}"
    else:
        certificate, key_path = ensure_tls_certificate(local_data_root() / "tls")
        transport.server_bind_host = args.bind_host
        transport.tls_server_cert_path = str(certificate)
        transport.tls_server_key_path = str(key_path)
        entry["tls_server_name"] = TLS_SERVER_NAME
        entry["tls_root_cert_pem"] = certificate.read_text()
        tls_label = "TLS, self-signed"

    key = rendezvous_key(args.config_name, args.run_id)
    entry_path = local_rendezvous_path(key)
    with _public_endpoint(args) as (host, port):
        entry_path.parent.mkdir(parents=True, exist_ok=True)
        entry_path.write_text(
            json.dumps({"host": host, "port": port, **entry}, indent=2)
        )
        print(
            f"[RLT] rendezvous {key}: {host}:{port} ({tls_label}) -> {entry_path}",
            flush=True,
        )
        try:
            yield
        finally:
            entry_path.unlink(missing_ok=True)


def _openpi_backend(args: argparse.Namespace) -> tuple[Any, tuple[int, int]]:
    """The OpenPI policy to serve and its image size, warmed up."""
    import numpy as np
    from openpi.models.model import IMAGE_RESOLUTION

    from armnet_rlt.openpi_rlt import OpenPIRLTPolicy, PolicyObservation

    policy = OpenPIRLTPolicy.from_checkpoint(
        args.checkpoint, args.config_name, default_prompt=args.prompt,
        noise_seed=args.seed,
    )
    height, width = IMAGE_RESOLUTION
    # Compile the sampler and the DSRL prefix/denoise path before serving.
    warm_observation = PolicyObservation(
        state=np.zeros(6, dtype=np.float32),
        images={
            name: np.zeros((height, width, 3), dtype=np.uint8)
            for name in ("front", "top", "wrist")
        },
        prompt=args.prompt,
    )
    policy.infer(warm_observation)
    policy.infer(warm_observation, exploration_std=1.0, steer=False)
    return policy, (height, width)


def _lerobot_backend(args: argparse.Namespace) -> Any:
    """A LeRobot policy backend for the checkpoint in --checkpoint."""
    import torch

    from armnet_rlt.lerobot_actor import (
        image_shapes,
        load_lerobot_policy,
        parse_image_size,
        policy_rename_map,
    )
    from armnet_rlt.lerobot_server import LeRobotPolicyBackend

    device = "cuda" if args.gpu != "cpu" and torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    policy, preprocessor, postprocessor = load_lerobot_policy(args.checkpoint, device)
    return LeRobotPolicyBackend(
        policy,
        preprocessor,
        postprocessor,
        shapes=image_shapes(
            policy,
            rename_map=policy_rename_map(args.checkpoint),
            size=parse_image_size(args.policy_image_size),
        ),
        n_action_steps=args.n_action_steps,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        served_from_learner=bool(args.steering_from_learner),
    )


def cmd_policy_server(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    from armnet_rlt.remote_policy import serve

    token = _learner_token()
    if args.policy_type == "lerobot":
        policy = _lerobot_backend(args)
        image_size = None
    elif args.policy_type == "lerobot-rl":
        from armnet_rlt.lerobot_rl import LeRobotRLPolicy

        if not (args.rl_token and args.norm_stats):
            raise SystemExit("--policy-type lerobot-rl needs --rl-token and --norm-stats")
        policy = LeRobotRLPolicy.from_checkpoint(
            args.checkpoint, args.rl_token, args.norm_stats, noise_seed=args.seed
        )
        image_size = LEROBOT_RL_IMAGE_SIZE
    elif args.policy_type == "pi05-lora":
        policy = _pi05_lora_backend(args)
        image_size = None
    else:
        policy, image_size = _openpi_backend(args)
    edge_tls = _edge_terminates_tls(args)
    own_tls = bool(args.tls_cert or args.tls_key)
    if own_tls and edge_tls:
        raise SystemExit("--tls-cert serves TLS itself; drop --public-endpoint-tls")
    bind_host = "127.0.0.1" if edge_tls else args.bind_host
    key = policy_rendezvous_key(args.config_name)
    entry_path = local_rendezvous_path(key)
    feed = None
    with serve(
        policy,
        bind=f"{bind_host}:{args.port}",
        image_size=image_size,
        auth_token=token,
        tls_cert_path=args.tls_cert,
        tls_key_path=args.tls_key,
        steering_from_learner=bool(args.steering_from_learner),
    ) as server, _public_endpoint(args) as (host, port):
        if args.steering_from_learner:
            from armnet_rlt.remote_policy import MAX_MESSAGE_BYTES
            from armnet_rlt.steering_feed import LearnerSteeringFeed

            learner_host, _, learner_port = args.steering_from_learner.rpartition(":")
            if args.policy_type in ("lerobot", "pi05-lora"):
                feed_options: dict[str, Any] = {
                    "installer": lambda weights, step, partial: server.run_locked(
                        policy.apply_weights, weights, step, partial
                    )
                }
            else:
                feed_config = _config(args, algorithm="dsrl")
                feed_options = {
                    "network": feed_config.network,
                    "noise_steps": feed_config.dsrl_noise_steps,
                }
            feed = LearnerSteeringFeed(
                server.apply_steering,
                host=learner_host or "127.0.0.1",
                port=int(learner_port),
                use_tls=bool(args.steering_learner_tls_name),
                token=token,
                server_name=args.steering_learner_tls_name,
                max_message_bytes=MAX_MESSAGE_BYTES,
                **feed_options,
            )
            feed.start()
            print(
                f"[RLT] policy server taking updates from the learner at "
                f"{args.steering_from_learner}",
                flush=True,
            )
        entry_path.parent.mkdir(parents=True, exist_ok=True)
        entry_path.write_text(
            json.dumps(
                {
                    "host": host,
                    "port": port,
                    "use_tls": edge_tls or own_tls,
                    "config_name": args.config_name,
                    "checkpoint": str(args.checkpoint),
                    "policy_type": args.policy_type,
                },
                indent=2,
            )
        )
        tls_label = (
            "TLS at the edge"
            if edge_tls
            else f"TLS, {args.tls_cert}" if own_tls else "no TLS"
        )
        print(
            f"[RLT] policy server {key}: {host}:{port} ({tls_label}) -> {entry_path}",
            flush=True,
        )
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            entry_path.unlink(missing_ok=True)


def _pi05_lora_backend(args: argparse.Namespace) -> Any:
    """π0.5 with LoRA adapters (a base checkpoint or a LoRA checkpoint), warmed up."""
    import numpy as np

    from armnet_rlt.pi05_lora import CAMERAS, IMAGE_SHAPE, Pi05LoRABackend, Pi05LoRAPolicy
    from armnet_rlt.openpi_rlt import PolicyObservation

    policy = Pi05LoRAPolicy.load(
        args.checkpoint, args.openpi_config, default_prompt=args.prompt, seed=args.seed
    )
    policy.infer(
        PolicyObservation(
            state=np.zeros(6, dtype=np.float32),
            images={camera: np.zeros((*IMAGE_SHAPE, 3), dtype=np.uint8) for camera in CAMERAS},
            prompt=args.prompt,
        )
    )
    return Pi05LoRABackend(
        policy, prompt=args.prompt, served_from_learner=bool(args.steering_from_learner)
    )


def cmd_pi05_streaming_bc(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    token = _learner_token()
    from types import SimpleNamespace

    from armnet_rlt.config import RLTActorLearnerConfig
    from armnet_rlt.lerobot_learner import run_pi05_streaming_bc

    cfg = SimpleNamespace(actor_learner=RLTActorLearnerConfig())
    with _serve(args, cfg, token):
        run_pi05_streaming_bc(
            cfg,
            checkpoint=args.checkpoint,
            config_name=args.openpi_config,
            run_dir=local_data_root() / "lerobot-sbc" / args.run_id,
            run_id=args.run_id,
            task=args.task,
            episodes_per_round=args.episodes_per_round,
            steps_per_round=args.steps_per_round,
            save_freq=args.save_freq,
            batch_size=args.batch_size,
            online_steps=args.online_steps,
            lr=args.lr,
            base_dataset=args.base_dataset,
            base_batch_fraction=args.base_batch_fraction,
            min_shaped_reward=args.min_shaped_reward,
            idle_timeout_s=args.idle_timeout_s,
            idle_min_episodes=args.idle_min_episodes,
            seed=args.seed,
            wandb_project=args.wandb_project or None,
        )


def cmd_streaming_bc(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    token = _learner_token()
    from armnet_rlt.learner import run_streaming_bc
    from armnet_rlt.learner_config import resolve_init_checkpoint

    ensure_norm_stats(args.config_name, args.checkpoint_repo)
    cfg = _config(
        args,
        bc_deviation_max=args.bc_deviation_max,
        bc_deviation_weight=args.bc_deviation_weight,
        actor_lr=args.actor_lr,
    )
    if args.online_steps:
        cfg.online_steps = args.online_steps
    if args.cache_name:
        cfg.demo_cache_path = str(
            Path(cfg.demo_cache_path).with_name(args.cache_name)
        )
    init_checkpoint = resolve_init_checkpoint(cfg, args.init_run_id, args.init_step)
    with _serve(args, cfg, token):
        run_streaming_bc(
            cfg,
            wandb_project=args.wandb_project or None,
            min_success_transitions=args.min_success_transitions,
            steps_per_transition=args.steps_per_transition,
            init_checkpoint=init_checkpoint,
            min_shaped_reward=args.min_shaped_reward,
            base_batch_fraction=args.base_batch_fraction,
            episodes_per_round=args.episodes_per_round,
            steps_per_round=args.steps_per_round,
            idle_timeout_s=args.idle_timeout_s,
            idle_min_episodes=args.idle_min_episodes,
            push_unchanged_weights=False,
        )


# Camera frames sent to a lerobot-rl server, (height, width): the demo dataset's size.
LEROBOT_RL_IMAGE_SIZE = (240, 426)


def cmd_train_rl_token(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    from armnet_rlt.lerobot_rl import train_rl_token

    train_rl_token(
        args.policy_path, args.dataset, args.out, steps=args.steps, batch_size=args.batch_size,
        lr=args.lr, seed=args.seed,
    )


def cmd_export_norm_stats(args: argparse.Namespace) -> None:
    from armnet_rlt.openpi_rlt import export_norm_stats

    export_norm_stats(args.checkpoint, args.config_name, args.out)
    print(f"wrote {args.out}")


def cmd_front(args: argparse.Namespace) -> None:
    import signal
    import sys

    from armnet_rlt.front import serve_front

    token = _learner_token()
    own_tls = bool(args.tls_cert or args.tls_key)
    edge_tls = args.public_endpoint_tls or (args.tunnel == "ngrok" and not args.public_endpoint)
    if own_tls == edge_tls:
        raise SystemExit(
            "the front serves the cell over TLS: --tls-cert and --tls-key, or an ngrok "
            "tunnel or --public-endpoint-tls, not both"
        )
    bind = f"{args.bind_host or ('127.0.0.1' if edge_tls else '0.0.0.0')}:{args.port}"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    upstreams = f"learner 127.0.0.1:{args.learner_port}, policy 127.0.0.1:{args.policy_port}"
    with serve_front(
        bind=bind,
        learner=f"127.0.0.1:{args.learner_port}",
        policy=f"127.0.0.1:{args.policy_port}",
        auth_token=token,
        tls_cert_path=args.tls_cert,
        tls_key_path=args.tls_key,
    ), contextlib.ExitStack() as stack:
        label = "TLS at the edge" if edge_tls else f"TLS, {args.tls_cert}"
        if args.tunnel == "none" and not args.public_endpoint:
            print(f"[RLT] front on {bind} ({label}) -> {upstreams}", flush=True)
        else:
            host, port = stack.enter_context(_public_endpoint(args))
            print(f"[RLT] front {host}:{port} ({label}) on {bind} -> {upstreams}", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


def cmd_lerobot_streaming_bc(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    token = _learner_token()
    from types import SimpleNamespace

    from armnet_rlt.config import RLTActorLearnerConfig
    from armnet_rlt.lerobot_learner import run_lerobot_streaming_bc

    cfg = SimpleNamespace(actor_learner=RLTActorLearnerConfig())
    with _serve(args, cfg, token):
        run_lerobot_streaming_bc(
            cfg,
            policy_path=args.policy_path,
            run_dir=local_data_root() / "lerobot-sbc" / args.run_id,
            run_id=args.run_id,
            task=args.task,
            episodes_per_round=args.episodes_per_round,
            steps_per_round=args.steps_per_round,
            save_freq=args.save_freq,
            batch_size=args.batch_size,
            online_steps=args.online_steps,
            lr=args.lr,
            ema_decay=args.ema_decay,
            base_dataset=args.base_dataset,
            base_batch_fraction=args.base_batch_fraction,
            num_workers=args.num_workers,
            min_shaped_reward=args.min_shaped_reward,
            idle_timeout_s=args.idle_timeout_s,
            idle_min_episodes=args.idle_min_episodes,
            wandb_project=args.wandb_project or None,
            resume=args.resume,
            seed=args.seed,
        )


def cmd_checkpoint_eval(args: argparse.Namespace) -> None:
    token = _learner_token()
    from types import SimpleNamespace

    from armnet_rlt.checkpoint_eval import run_checkpoint_eval
    from armnet_rlt.config import RLTActorLearnerConfig

    cfg = SimpleNamespace(actor_learner=RLTActorLearnerConfig())
    with _serve(args, cfg, token):
        run_checkpoint_eval(
            cfg,
            train_dir=args.train_dir or None,
            checkpoints=args.checkpoint or None,
            base_checkpoint=args.base_checkpoint or None,
            run_dir=local_data_root() / "checkpoint-eval" / args.run_id,
            run_id=args.run_id,
            rollouts_per_checkpoint=args.rollouts_per_checkpoint,
            final_step=args.final_step,
            first_step=args.first_step,
            wandb_project=args.wandb_project or None,
        )


def cmd_online(args: argparse.Namespace) -> None:
    _select_gpu(args.gpu)
    token = _learner_token()
    from armnet_rlt.learner import run_learner

    ensure_norm_stats(args.config_name, args.checkpoint_repo)
    cfg = _config(
        args,
        max_demo_pretrain_steps=args.pretrain_steps,
        online_steps=args.online_steps,
        online_batch_fraction=args.online_batch_fraction,
        save_freq=args.save_freq,
        algorithm=args.algorithm,
        dsrl_noise_bound=args.dsrl_noise_bound,
        dsrl_noise_steps=args.dsrl_noise_steps,
        dsrl_target_entropy=args.dsrl_target_entropy,
        dsrl_alpha_init=args.dsrl_alpha_init,
        residual_actor=args.residual_actor,
        residual_scale=args.residual_scale,
        critic_action_residual=args.critic_action_residual,
        critic_action_gain=args.critic_action_gain,
        safety_trip_penalty=args.safety_trip_penalty,
        seed=args.seed,
    )
    with _serve(args, cfg, token):
        run_learner(
            cfg,
            offline_only=False,
            resume=args.resume,
            wandb_project=args.wandb_project or None,
            idle_timeout_s=args.idle_timeout_s,
            idle_min_episodes=args.idle_min_episodes,
            max_episodes=args.max_episodes,
            checkpoint_every_episodes=args.checkpoint_every_episodes,
            reward_plugin=_load_callable(args.reward_plugin) if args.reward_plugin else None,
        )


def _load_callable(spec: str) -> Any:
    """The function named by ``module:function``."""
    import importlib

    module, _, name = spec.partition(":")
    if not module or not name:
        raise SystemExit(f"--reward-plugin must be module:function, got {spec!r}")
    return getattr(importlib.import_module(module), name)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Any, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(handler=handler)
        command.add_argument(
            "--gpu", default="", help="CUDA_VISIBLE_DEVICES for this run, e.g. 1"
        )
        return command

    def add_run(command: argparse.ArgumentParser) -> None:
        command.add_argument("--config-name", default=MULTITASK_CONFIG)
        command.add_argument("--run-id", default="")
        command.add_argument("--embodiment", default="so101")
        command.add_argument("--seed", type=int, default=42, help="training seed")
        command.add_argument("--wandb-project", default="")
        command.add_argument(
            "--checkpoint-repo",
            default="",
            help="HuggingFace checkpoint to take normalization stats from",
        )

    def add_transport(command: argparse.ArgumentParser, push_help: str) -> None:
        command.add_argument(
            "--push-interval-s", type=float, default=5.0, help=push_help
        )
        command.add_argument("--bind-host", default="0.0.0.0")
        command.add_argument("--port", type=int, default=LEARNER_PORT)
        command.add_argument(
            "--tunnel",
            choices=("ngrok", "ngrok-tcp", "none"),
            default="ngrok",
            help="How the cell reaches this machine: an ngrok HTTPS endpoint, "
            "a raw ngrok TCP tunnel, or --public-endpoint",
        )
        command.add_argument(
            "--public-endpoint",
            default="",
            help="<host>:<port> the cell connects to; skips starting a tunnel",
        )
        command.add_argument(
            "--public-endpoint-tls",
            action="store_true",
            help="The public endpoint terminates TLS and forwards plaintext; "
            "serve without TLS",
        )
        command.add_argument(
            "--tls-cert",
            default="",
            help="Serve TLS with this PEM certificate chain instead of the "
            "self-signed one",
        )
        command.add_argument("--tls-key", default="", help="Key for --tls-cert")

    assets = add("assets", cmd_assets, "download the normalization stats")
    assets.add_argument("--config-name", default=MULTITASK_CONFIG)
    assets.add_argument("--checkpoint-repo", default="")

    cache = add("cache", cmd_cache, "build a demonstration cache (needs OpenPI)")
    cache.add_argument(
        "--preset", choices=("multitask", "green-button"), default="multitask"
    )
    cache.add_argument("--inference-batch-size", type=int, default=4)
    cache.add_argument("--config-name", default="", help="Overrides the preset")
    cache.add_argument(
        "--checkpoint",
        default="",
        help="HuggingFace repo or local OpenPI checkpoint; overrides the preset",
    )
    cache.add_argument("--dataset", default="", help="Overrides the preset")
    cache.add_argument("--prompt", default="", help="Overrides the preset")

    bc_cache = add(
        "bc-cache", cmd_bc_cache, "build a cache from recorded rollouts (needs OpenPI)"
    )
    bc_cache.add_argument(
        "--manifest",
        required=True,
        help="JSON file with `datasets`, each holding `repo_id` and `episodes`",
    )
    bc_cache.add_argument("--inference-batch-size", type=int, default=4)
    bc_cache.add_argument("--prompt", default=GREEN_BUTTON_PROMPT)
    bc_cache.add_argument("--cache-name", default="rlt_bc_cache.pt")
    bc_cache.add_argument(
        "--checkpoint",
        default="",
        help="HuggingFace repo or local OpenPI checkpoint that encodes the "
        "episodes (default: the config's checkpoint)",
    )

    bc = add("bc", cmd_bc, "train an actor by cloning a cache's recorded actions")
    add_run(bc)
    bc.add_argument("--steps", type=int, default=5_000)
    bc.add_argument("--cache-name", default="rlt_bc_cache.pt")
    bc.add_argument(
        "--save-freq", type=int, default=None, help="Steps between checkpoints (config default 500)"
    )
    bc.add_argument(
        "--init-run-id",
        default="",
        help="Start from this run's actor",
    )
    bc.add_argument("--init-step", type=int, default=0)

    streaming = add(
        "streaming-bc",
        cmd_streaming_bc,
        "serve a learner that clones the successes a live actor sends",
    )
    add_run(streaming)
    streaming.add_argument(
        "--cache-name",
        default="",
        help="Transition cache drawn with --base-batch-fraction (default: the "
        "task's demo cache)",
    )
    streaming.add_argument("--min-success-transitions", type=int, default=32)
    streaming.add_argument("--steps-per-transition", type=int, default=1)
    streaming.add_argument("--online-steps", type=int, default=0)
    streaming.add_argument("--init-run-id", default="")
    streaming.add_argument("--init-step", type=int, default=0)
    streaming.add_argument("--min-shaped-reward", type=float, default=0.0)
    streaming.add_argument("--base-batch-fraction", type=float, default=0.0)
    streaming.add_argument("--bc-deviation-max", type=float, default=0.0)
    streaming.add_argument("--bc-deviation-weight", type=float, default=1.0)
    streaming.add_argument("--episodes-per-round", default="0")
    streaming.add_argument("--steps-per-round", type=int, default=0)
    streaming.add_argument("--actor-lr", type=float, default=0.0)
    streaming.add_argument("--idle-timeout-s", type=float, default=600.0)
    streaming.add_argument("--idle-min-episodes", type=int, default=5)
    add_transport(
        streaming,
        "Seconds between weight pushes while a round is training; a finished "
        "round always pushes",
    )

    lerobot_sbc = add(
        "lerobot-streaming-bc",
        cmd_lerobot_streaming_bc,
        "serve a learner that fine-tunes a LeRobot policy on the successes a live actor sends",
    )
    lerobot_sbc.add_argument("--config-name", default="eval")
    lerobot_sbc.add_argument("--run-id", default="")
    lerobot_sbc.add_argument("--seed", type=int, default=42, help="training seed")
    lerobot_sbc.add_argument("--wandb-project", default="")
    lerobot_sbc.add_argument(
        "--policy-path", default="", help="pretrained_model directory to start from"
    )
    lerobot_sbc.add_argument(
        "--task", default=GREEN_BUTTON_PROMPT, help="Instruction for a language-conditioned policy"
    )
    lerobot_sbc.add_argument(
        "--resume",
        action="store_true",
        help="Continue the run of --run-id from its newest checkpoint and saved successes",
    )
    lerobot_sbc.add_argument("--episodes-per-round", default="30,30,20")
    lerobot_sbc.add_argument("--steps-per-round", type=int, default=300)
    lerobot_sbc.add_argument(
        "--save-freq", type=int, default=300, help="Learner steps between checkpoints and weight pushes"
    )
    lerobot_sbc.add_argument("--batch-size", type=int, default=32)
    lerobot_sbc.add_argument("--online-steps", type=int, default=1800)
    lerobot_sbc.add_argument(
        "--lr", type=float, default=0.0, help="0 keeps the policy's optimizer_lr"
    )
    lerobot_sbc.add_argument(
        "--ema-decay",
        type=float,
        default=0.998,
        help="Checkpoint and push a moving average of the weights; 0 turns it off",
    )
    lerobot_sbc.add_argument(
        "--base-dataset", default="", help="Offline LeRobot dataset mixed into every batch"
    )
    lerobot_sbc.add_argument("--base-batch-fraction", type=float, default=0.0)
    lerobot_sbc.add_argument("--num-workers", type=int, default=8)
    lerobot_sbc.add_argument("--min-shaped-reward", type=float, default=0.0)
    lerobot_sbc.add_argument("--idle-timeout-s", type=float, default=600.0)
    lerobot_sbc.add_argument("--idle-min-episodes", type=int, default=5)
    add_transport(
        lerobot_sbc,
        "Minimum seconds between weight pushes; weights are pushed when a round finishes",
    )

    pi05_sbc = add(
        "pi05-streaming-bc",
        cmd_pi05_streaming_bc,
        "serve a learner that trains π0.5's LoRA adapters on the successes a live actor sends",
    )
    pi05_sbc.add_argument("--config-name", default="eval")
    pi05_sbc.add_argument("--run-id", default="")
    pi05_sbc.add_argument("--seed", type=int, default=42, help="training seed")
    pi05_sbc.add_argument("--wandb-project", default="")
    pi05_sbc.add_argument("--checkpoint", required=True, help="base Pi0RL checkpoint directory")
    pi05_sbc.add_argument("--openpi-config", default=MULTITASK_CONFIG)
    pi05_sbc.add_argument("--task", default=GREEN_BUTTON_PROMPT)
    pi05_sbc.add_argument("--episodes-per-round", default="20")
    pi05_sbc.add_argument("--steps-per-round", type=int, default=300)
    pi05_sbc.add_argument(
        "--save-freq", type=int, default=300, help="Learner steps between checkpoints and weight pushes"
    )
    pi05_sbc.add_argument("--batch-size", type=int, default=16)
    pi05_sbc.add_argument("--online-steps", type=int, default=1800)
    pi05_sbc.add_argument("--lr", type=float, default=1e-4)
    pi05_sbc.add_argument(
        "--base-dataset", default="", help="Offline LeRobot dataset mixed into every batch"
    )
    pi05_sbc.add_argument("--base-batch-fraction", type=float, default=0.0)
    pi05_sbc.add_argument("--min-shaped-reward", type=float, default=0.0)
    pi05_sbc.add_argument("--idle-timeout-s", type=float, default=600.0)
    pi05_sbc.add_argument("--idle-min-episodes", type=int, default=5)
    add_transport(
        pi05_sbc,
        "Minimum seconds between weight pushes; weights are pushed when a round finishes",
    )

    checkpoint_eval = add(
        "checkpoint-eval",
        cmd_checkpoint_eval,
        "serve a lerobot-train run's checkpoints to a cell actor and log each one's success rate",
    )
    checkpoint_eval.add_argument("--config-name", default="eval")
    checkpoint_eval.add_argument("--run-id", default="")
    checkpoint_eval.add_argument("--wandb-project", default="")
    checkpoint_eval.add_argument(
        "--train-dir", default="", help="lerobot-train --output_dir whose checkpoints are evaluated in step order"
    )
    checkpoint_eval.add_argument(
        "--checkpoint",
        action="append",
        help="A pretrained_model directory to evaluate (repeatable); labelled by "
        "the step in its path. Replaces --train-dir",
    )
    checkpoint_eval.add_argument(
        "--base-checkpoint",
        default="",
        help="pretrained_model directory the actor loads at start (default: the first --checkpoint)",
    )
    checkpoint_eval.add_argument("--rollouts-per-checkpoint", type=int, default=10)
    checkpoint_eval.add_argument(
        "--final-step", type=int, default=None, help="Stop after this checkpoint (default: the last --checkpoint)"
    )
    checkpoint_eval.add_argument(
        "--first-step", type=int, default=0, help="Skip checkpoints before this step"
    )
    add_transport(checkpoint_eval, "Minimum seconds between weight pushes")

    online = add(
        "online",
        cmd_online,
        "serve the TD3 learner: demo pretraining, then online updates",
    )
    add_run(online)
    online.add_argument("--pretrain-steps", type=int, default=5_000)
    online.add_argument("--online-steps", type=int, default=300_000)
    online.add_argument("--online-batch-fraction", type=float, default=0.5)
    online.add_argument(
        "--save-freq", type=int, default=None, help="Learner steps between checkpoints (config default 500)"
    )
    online.add_argument("--resume", action="store_true")
    online.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Stop after this many actor episodes (0: stop at --online-steps)",
    )
    online.add_argument(
        "--reward-plugin",
        default="",
        help="module:function called with each episode's transitions and camera frames "
        "(from an --episode-frames actor) to rewrite its rewards, e.g. "
        "armnet_rlt.robometer_reward:shape",
    )
    online.add_argument(
        "--checkpoint-every-episodes",
        type=int,
        default=0,
        help="Also save a checkpoint every this many episodes (episode_checkpoints.jsonl)",
    )
    online.add_argument("--idle-timeout-s", type=float, default=600.0)
    online.add_argument("--idle-min-episodes", type=int, default=5)
    online.add_argument(
        "--algorithm",
        choices=("rlt", "dsrl"),
        default="rlt",
        help="rlt refines the base chunk; dsrl steers the base policy's noise "
        "(no demo pretraining, online transitions only)",
    )
    online.add_argument(
        "--dsrl-noise-bound",
        type=float,
        default=1.5,
        help="DSRL noise actions are clipped to [-bound, bound]",
    )
    online.add_argument(
        "--dsrl-noise-steps",
        type=int,
        default=5,
        help="Rows of noise the DSRL actor outputs; the last row is repeated "
        "over the rest of the chunk",
    )
    online.add_argument(
        "--dsrl-target-entropy",
        type=float,
        default=0.0,
        help="DSRL SAC target entropy of the noise policy, summed over its "
        "noise dimensions",
    )
    online.add_argument(
        "--dsrl-alpha-init",
        type=float,
        default=1.0,
        help="DSRL SAC initial entropy temperature",
    )
    online.add_argument(
        "--residual-actor",
        action="store_true",
        help="rlt only: actor = reference + residual_scale * tanh(head), starting at the reference",
    )
    online.add_argument("--residual-scale", type=float, default=0.25)
    online.add_argument(
        "--critic-action-residual",
        action="store_true",
        help="rlt only: critic sees critic_action_gain * (action - reference chunk)",
    )
    online.add_argument(
        "--safety-trip-penalty",
        type=float,
        default=None,
        help="terminal reward of a safety-tripped episode is this many "
        "success-failure reward gaps below a failure (dsrl and rlt)",
    )
    online.add_argument("--critic-action-gain", type=float, default=10.0)
    add_transport(online, "Seconds between weight pushes")

    rl_token = add(
        "train-rl-token",
        cmd_train_rl_token,
        "train an RL token on a frozen SmolVLA or DiT policy's embeddings of a dataset",
    )
    rl_token.add_argument("--policy-path", required=True, help="LeRobot pretrained_model directory")
    rl_token.add_argument("--dataset", required=True, help="LeRobot dataset repo id")
    rl_token.add_argument("--out", required=True)
    rl_token.add_argument("--steps", type=int, default=5000)
    rl_token.add_argument("--batch-size", type=int, default=32)
    rl_token.add_argument("--lr", type=float, default=1e-4)
    rl_token.add_argument("--seed", type=int, default=42)
    norm = add(
        "export-norm-stats",
        cmd_export_norm_stats,
        "write an OpenPI checkpoint's actor normalization to an .npz (for lerobot-rl servers)",
    )
    norm.add_argument("--checkpoint", required=True)
    norm.add_argument("--config-name", default=MULTITASK_CONFIG)
    norm.add_argument("--out", required=True)
    policy_server = add(
        "policy-server",
        cmd_policy_server,
        "serve OpenPI RLT inference to cell actors started with --remote-policy",
    )
    policy_server.add_argument("--config-name", default=MULTITASK_CONFIG)
    policy_server.add_argument(
        "--policy-type",
        choices=("openpi", "lerobot", "lerobot-rl", "pi05-lora"),
        default="openpi",
        help="openpi: the RLT/DSRL base policy; lerobot: a LeRobot policy "
        "(Diffusion, SmolVLA, ...) for --policy-type lerobot actors; lerobot-rl: a "
        "SmolVLA or DiT base policy with an RL token, for RLT/DSRL actors; pi05-lora: "
        "π0.5 with LoRA adapters for --policy-type lerobot actors",
    )
    policy_server.add_argument("--rl-token", default="", help="lerobot-rl: train-rl-token output")
    policy_server.add_argument(
        "--norm-stats", default="", help="lerobot-rl: export-norm-stats output of the π0.5 task"
    )
    policy_server.add_argument(
        "--checkpoint",
        required=True,
        help="Local OpenPI checkpoint directory, or a LeRobot pretrained_model "
        "directory with --policy-type lerobot, or a base or LoRA checkpoint with pi05-lora",
    )
    policy_server.add_argument(
        "--openpi-config",
        default=MULTITASK_CONFIG,
        help="OpenPI config of a pi05-lora base checkpoint",
    )
    policy_server.add_argument("--prompt", default=GREEN_BUTTON_PROMPT)
    policy_server.add_argument(
        "--seed", type=int, default=42, help="seed of the exploration noise and sampling"
    )
    policy_server.add_argument(
        "--n-action-steps",
        type=int,
        default=0,
        help="Actions a chunking LeRobot policy returns per inference; "
        "0 keeps the policy's n_action_steps",
    )
    policy_server.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="Temporal ensembling coefficient for a chunking LeRobot policy",
    )
    policy_server.add_argument(
        "--policy-image-size",
        default="",
        help="<height>x<width> the server resizes camera images to for a "
        "LeRobot policy; empty uses the policy config",
    )
    policy_server.add_argument("--bind-host", default="0.0.0.0")
    policy_server.add_argument("--port", type=int, default=LEARNER_PORT + 1)
    policy_server.add_argument(
        "--tunnel",
        choices=("ngrok", "none"),
        default="ngrok",
        help="An ngrok HTTPS endpoint, or --public-endpoint (plaintext unless "
        "--public-endpoint-tls)",
    )
    policy_server.add_argument(
        "--public-endpoint",
        default="",
        help="<host>:<port> the cell connects to; skips starting a tunnel",
    )
    policy_server.add_argument(
        "--public-endpoint-tls",
        action="store_true",
        help="The public endpoint terminates TLS and forwards plaintext; "
        "the cell connects with TLS",
    )
    policy_server.add_argument(
        "--tls-cert",
        default="",
        help="Serve TLS with this PEM certificate chain behind a raw TCP forwarder",
    )
    policy_server.add_argument("--tls-key", default="", help="Key for --tls-cert")
    policy_server.add_argument(
        "--steering-from-learner",
        default="",
        help="<host>:<port> of the learner; the server installs the DSRL actor "
        "or the checkpoint-eval weights from its parameter stream",
    )
    policy_server.add_argument(
        "--steering-learner-tls-name",
        default="",
        help="TLS name of the learner's certificate; plaintext when empty",
    )
    policy_server.add_argument("--run-id", default="policy-server")
    policy_server.add_argument("--embodiment", default="so101")

    front = commands.add_parser(
        "front",
        help="One public endpoint for the learner and the policy server on this machine",
    )
    front.set_defaults(handler=cmd_front)
    front.add_argument("--port", type=int, default=LEARNER_PORT - 1)
    front.add_argument("--learner-port", type=int, default=LEARNER_PORT)
    front.add_argument("--policy-port", type=int, default=LEARNER_PORT + 1)
    front.add_argument(
        "--bind-host",
        default="",
        help="Listen address (default 0.0.0.0, or 127.0.0.1 behind TLS at the edge)",
    )
    front.add_argument(
        "--tunnel",
        choices=("ngrok", "none"),
        default="ngrok",
        help="An ngrok HTTPS endpoint, or --public-endpoint",
    )
    front.add_argument(
        "--public-endpoint", default="", help="<host>:<port> the cell connects to"
    )
    front.add_argument(
        "--public-endpoint-tls",
        action="store_true",
        help="TLS is terminated before the front, which serves plaintext",
    )
    front.add_argument("--tls-cert", default="", help="Serve TLS with this PEM certificate chain")
    front.add_argument("--tls-key", default="", help="Key for --tls-cert")
    return parser


def main(argv: list[str] | None = None) -> None:
    _load_env()
    args = _parser().parse_args(argv)
    if hasattr(args, "run_id") and not args.run_id:
        args.run_id = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
    if hasattr(args, "run_id"):
        print(
            f"[RLT] learner key: {rendezvous_key(args.config_name, args.run_id)}",
            flush=True,
        )
    args.handler(args)


if __name__ == "__main__":
    main()
