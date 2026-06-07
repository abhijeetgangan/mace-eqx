import json
import math
import os
import socket
import subprocess
import sys
import textwrap


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_script(script: str, env: dict[str, str]) -> tuple[int, str, str]:
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return result.returncode, result.stdout, result.stderr


def _result_from_stdout(stdout: str) -> dict:
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line.removeprefix("RESULT "))
    raise AssertionError(f"No RESULT line found in stdout:\n{stdout}")


def _assert_close(value: float, expected: float) -> None:
    assert math.isclose(value, expected, rel_tol=1e-5, abs_tol=1e-6)


def test_single_local_pmap_and_distributed_mace_training_step_agree():
    local_script = textwrap.dedent(
        """
        import json
        import sys
        from pathlib import Path

        import equinox as eqx
        import jax
        import jax.numpy as jnp
        import jraph
        import numpy as np

        sys.path.insert(0, str(Path("tests").resolve()))
        from conftest import small_model
        from mace_eqx.train import init_jraph_optimizer, pmap_train_jraph_step, train_jraph_step
        from mace_eqx.train_cli import _replicate_for_devices

        assert jax.local_device_count() == 2

        positions = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], jnp.float32)
        graph = jraph.GraphsTuple(
            n_node=jnp.array([2], jnp.int32),
            n_edge=jnp.array([2], jnp.int32),
            nodes={
                "species": jnp.array([0, 1], jnp.int32),
                "positions": positions,
                "forces": jnp.zeros_like(positions),
            },
            edges={"shifts": jnp.zeros((2, 3), jnp.float32)},
            senders=jnp.array([0, 1], jnp.int32),
            receivers=jnp.array([1, 0], jnp.int32),
            globals={
                "cell": jnp.asarray(np.eye(3), jnp.float32)[None, ...],
                "energy": jnp.array([0.0], jnp.float32),
                "stress": None,
            },
        )
        padded = next(jraph.dynamically_batch(iter([graph]), n_node=4, n_edge=3, n_graph=2))
        model = small_model()

        tx, opt_state = init_jraph_optimizer(model, learning_rate=1e-4)
        single_model, _, single_loss, single_metrics = train_jraph_step(
            model, opt_state, padded, tx
        )

        tx, opt_state = init_jraph_optimizer(model, learning_rate=1e-4)
        pmap_model, _, _, pmap_loss, pmap_metrics = pmap_train_jraph_step(
            _replicate_for_devices(model, 2),
            _replicate_for_devices(model, 2),
            _replicate_for_devices(opt_state, 2),
            _replicate_for_devices(padded, 2),
            tx,
            jnp.asarray(0),
            1.0,
            1.0,
            0.0,
            "huber",
            0.999,
        )
        single_leaves = jax.tree.leaves(eqx.filter(single_model, eqx.is_inexact_array))
        pmap_leaves = jax.tree.leaves(eqx.filter(pmap_model, eqx.is_inexact_array))
        pmap_update_max_abs_diff = [
            max(
                float(jnp.max(jnp.abs(pmap_leaf[device] - single_leaf)))
                for single_leaf, pmap_leaf in zip(single_leaves, pmap_leaves)
            )
            for device in range(2)
        ]

        print(
            "RESULT "
            + json.dumps(
                {
                    "single_loss": float(single_loss),
                    "single_force_mae": float(single_metrics["force_mae"]),
                    "pmap_loss": [float(x) for x in pmap_loss],
                    "pmap_force_mae": [float(x) for x in pmap_metrics["force_mae"]],
                    "pmap_update_max_abs_diff": pmap_update_max_abs_diff,
                }
            ),
            flush=True,
        )
        """
    )
    local_env = os.environ.copy()
    local_env["JAX_PLATFORMS"] = "cpu"
    local_env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    returncode, stdout, stderr = _run_script(local_script, local_env)
    assert returncode == 0, stdout + stderr
    local_result = _result_from_stdout(stdout)
    for loss in local_result["pmap_loss"]:
        _assert_close(loss, local_result["single_loss"])
    for force_mae in local_result["pmap_force_mae"]:
        _assert_close(force_mae, local_result["single_force_mae"])
    for update_diff in local_result["pmap_update_max_abs_diff"]:
        _assert_close(update_diff, 0.0)

    coordinator = f"127.0.0.1:{_free_local_port()}"
    distributed_script = textwrap.dedent(
        """
        import json
        import os
        import sys
        from pathlib import Path

        import equinox as eqx
        import jax
        import jax.numpy as jnp
        import jraph
        import numpy as np
        import optax

        sys.path.insert(0, str(Path("tests").resolve()))
        from conftest import small_model
        from mace_eqx.train import init_jraph_optimizer, jraph_loss_fn, train_jraph_step
        from mace_eqx.train_cli import _replicate_for_devices

        process_id = int(os.environ["MACE_EQX_PROCESS_ID"])
        jax.distributed.initialize(
            coordinator_address=os.environ["MACE_EQX_COORDINATOR"],
            num_processes=2,
            process_id=process_id,
            initialization_timeout=30,
            heartbeat_timeout_seconds=30,
            shutdown_timeout_seconds=10,
        )
        assert jax.process_count() == 2

        local_devices = jax.local_device_count()
        positions = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], jnp.float32)
        graph = jraph.GraphsTuple(
            n_node=jnp.array([2], jnp.int32),
            n_edge=jnp.array([2], jnp.int32),
            nodes={
                "species": jnp.array([0, 1], jnp.int32),
                "positions": positions,
                "forces": jnp.zeros_like(positions),
            },
            edges={"shifts": jnp.zeros((2, 3), jnp.float32)},
            senders=jnp.array([0, 1], jnp.int32),
            receivers=jnp.array([1, 0], jnp.int32),
            globals={
                "cell": jnp.asarray(np.eye(3), jnp.float32)[None, ...],
                "energy": jnp.array([0.0], jnp.float32),
                "stress": None,
            },
        )
        padded = next(jraph.dynamically_batch(iter([graph]), n_node=4, n_edge=3, n_graph=2))
        model = small_model()
        tx, opt_state = init_jraph_optimizer(model, learning_rate=1e-4)
        single_model, _, single_loss, single_metrics = train_jraph_step(
            model, opt_state, padded, tx
        )
        single_leaves = jax.tree.leaves(eqx.filter(single_model, eqx.is_inexact_array))

        params, static = eqx.partition(model, eqx.is_inexact_array)
        leaves, treedef = jax.tree.flatten(params)
        tx = optax.adamw(learning_rate=1e-4, weight_decay=0.0)
        opt_state = tx.init(tuple(leaves))
        leaves = tuple(_replicate_for_devices(leaf, local_devices) for leaf in leaves)
        opt_state = _replicate_for_devices(opt_state, local_devices)
        padded = _replicate_for_devices(padded, local_devices)

        def combine(leaves):
            return eqx.combine(jax.tree.unflatten(treedef, leaves), static)

        def distributed_train_step(leaves, opt_state, graph):
            def loss_from_leaves(leaves):
                return jraph_loss_fn(combine(leaves), graph)

            (loss, metrics), grads = jax.value_and_grad(loss_from_leaves, has_aux=True)(leaves)
            grads = jax.lax.pmean(grads, axis_name="device")
            loss = jax.lax.pmean(loss, axis_name="device")
            force_mae = jax.lax.pmean(metrics["force_mae"], axis_name="device")
            updates, opt_state = tx.update(grads, opt_state, leaves)
            leaves = tuple(jax.tree.map(lambda param, update: param + update, leaves, updates))
            return leaves, opt_state, loss, force_mae

        distributed_train_step = jax.pmap(distributed_train_step, axis_name="device")
        leaves, opt_state, loss, force_mae = distributed_train_step(
            leaves, opt_state, padded
        )
        assert jax.device_count() == 2
        assert loss.shape == (local_devices,)
        assert force_mae.shape == (local_devices,)
        assert jnp.all(jnp.isfinite(loss))
        assert jnp.all(jnp.isfinite(force_mae))
        update_max_abs_diff = max(
            float(jnp.max(jnp.abs(leaf[0] - single_leaf)))
            for single_leaf, leaf in zip(single_leaves, leaves)
        )
        print(
            "RESULT "
            + json.dumps(
                {
                    "process_id": process_id,
                    "single_loss": float(single_loss),
                    "single_force_mae": float(single_metrics["force_mae"]),
                    "distributed_loss": [float(x) for x in loss],
                    "distributed_force_mae": [float(x) for x in force_mae],
                    "distributed_update_max_abs_diff": update_max_abs_diff,
                    "global_devices": jax.device_count(),
                }
            ),
            flush=True,
        )

        if hasattr(jax.distributed, "shutdown"):
            jax.distributed.shutdown()
        """
    )

    processes: list[subprocess.Popen[str]] = []
    for process_id in range(2):
        env = os.environ.copy()
        env["MACE_EQX_COORDINATOR"] = coordinator
        env["MACE_EQX_PROCESS_ID"] = str(process_id)
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
        processes.append(
            subprocess.Popen(
                [sys.executable, "-c", distributed_script],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )

    outputs: list[tuple[int, str, str]] = []
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=60)
            outputs.append((process.returncode, stdout, stderr))
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()

    failures = [
        f"returncode={returncode}\nstdout={stdout}\nstderr={stderr}"
        for returncode, stdout, stderr in outputs
        if returncode != 0
    ]
    assert not failures, "\n\n".join(failures)
    distributed_results = [_result_from_stdout(stdout) for _, stdout, _ in outputs]
    assert {result["process_id"] for result in distributed_results} == {0, 1}
    for result in distributed_results:
        assert result["global_devices"] == 2
        _assert_close(result["single_loss"], local_result["single_loss"])
        _assert_close(result["single_force_mae"], local_result["single_force_mae"])
        for loss in result["distributed_loss"]:
            _assert_close(loss, local_result["single_loss"])
        for force_mae in result["distributed_force_mae"]:
            _assert_close(force_mae, local_result["single_force_mae"])
        _assert_close(result["distributed_update_max_abs_diff"], 0.0)
