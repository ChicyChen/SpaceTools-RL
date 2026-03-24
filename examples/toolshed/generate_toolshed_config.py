#!/usr/bin/env python3
"""
Generate a Verl-compatible YAML config containing *only* the Toolshed
tools that currently have live actors.

This script queries the running Toolshed router via its new
``export_openai_schemas`` method, then writes the result to a YAML file that
Verl can consume (``{"tools": [...]}``).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import yaml
import ray


def generate_live_toolshed_config(
    *,
    output: Path,
    router_name: str = "toolshed_router",
    namespace: str = "toolshed",
    timeout: int = 30,
    include_code_executor: bool = True,
    use_image_by_index: bool = True,
    trace_project: str = None,
    trace_experiment: str = None,
) -> None:
    """Query the live Toolshed router and dump YAML.

    Args:
        output: Path to write the YAML file to.
        router_name: Router actor name (default ``toolshed_router``).
        namespace: Ray namespace (default ``toolshed``).
        timeout: Timeout stored in the generated tool configs.
        include_code_executor: Whether to append the ``execute_python`` tool.
        use_image_by_index: Whether to use image_index instead of image parameter.
        trace_project: Optional Weave project name for tracing.
        trace_experiment: Optional Weave experiment name for tracing.
        
    """

    # ------------------------------------------------------------------
    # Ray cluster connection
    # ------------------------------------------------------------------
    if not ray.is_initialized():
        ray.init(address="auto", ignore_reinit_error=True)

    # ------------------------------------------------------------------
    # Locate router actor – retry until it appears or the overall timeout
    # elapses.  This makes the script robust against races where the
    # Toolshed process hasn't yet created the actor when this script is
    # invoked.
    # ------------------------------------------------------------------

    router = None
    first_wait_msg_printed = False
    last_print_time = 0.0  # throttle periodic status prints

    while router is None:
        try:
            router = ray.get_actor(router_name, namespace=namespace)
        except ValueError:
            # Actor not found yet – wait indefinitely and inform the user periodically.
            current_time = time.monotonic()
            if not first_wait_msg_printed or (current_time - last_print_time) > 30:
                # Print the initial message immediately and then every 30 s afterwards.
                print(
                    f"Router '{router_name}' not found – still waiting for it to become available..."
                )
                first_wait_msg_printed = True
                last_print_time = current_time
            time.sleep(5)
            continue

    print(f"Found router '{router_name}' in namespace '{namespace}'")

    # ------------------------------------------------------------------
    # Wait until the router reports it is ready (initialize() completed).
    # ------------------------------------------------------------------
    first_ready_msg_printed = False
    last_ready_print_time = 0.0
    while True:
        try:
            ready = ray.get(router.is_ready.remote())
        except Exception:  # router may still be starting – retry
            ready = False

        if ready:
            break

        current_time = time.monotonic()
        if not first_ready_msg_printed or (current_time - last_ready_print_time) > 30:
            # Inform the user that router initialization is still in progress.
            print("Router found but not ready – waiting for initialization to complete...")
            first_ready_msg_printed = True
            last_ready_print_time = current_time
        time.sleep(5)

    available_tools = ray.get(router.get_available_tools.remote())
    print(f"Found available tools: {available_tools}")
    time.sleep(1)

    # Ask router for schemas.
    schemas: List[dict] = ray.get(
        router.export_openai_schemas.remote(
            timeout=timeout,
            include_code_executor=include_code_executor,
            use_image_by_index=use_image_by_index,
        )
    )
    
    # Add trace configuration to each tool's config if provided
    # We use the standard VERL trainer field names (project_name, experiment_name)
    # which are already passed to rollout workers
    if trace_project or trace_experiment:
        for schema in schemas:
            if "config" not in schema:
                schema["config"] = {}
            if trace_project:
                # Use VERL's standard field name
                schema["config"]["project_name"] = trace_project
            if trace_experiment:
                # Use VERL's standard field name
                schema["config"]["experiment_name"] = trace_experiment

    # Wrap in Verl expected format and write YAML.
    data = {"tools": schemas}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as fp:
        yaml.safe_dump(data, fp, default_flow_style=False, sort_keys=False)

    print(f"Wrote {len(schemas)} tool schemas to {output}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate Toolshed YAML for Verl from *running* actors only"
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("toolshed_tool_config.yaml"),
        help="Destination YAML file",
    )
    p.add_argument("--router-name", default="toolshed_router")
    p.add_argument("--namespace", default="toolshed")
    p.add_argument("--timeout", type=int, default=30)
    # Removed wait-seconds; the script waits until router is available
    p.add_argument(
        "--include-code-executor",
        action="store_true",
        help="Include the special execute_python tool",
    )
    p.add_argument(
        "--use-image-by-index",
        action="store_true",
        help="Expose image_index integer instead of heavy image parameter",
    )
    # Trace configuration
    p.add_argument(
        "--trace-project",
        help="Weave project name for tracing (passed to tool configs)",
    )
    p.add_argument(
        "--trace-experiment", 
        help="Weave experiment name for tracing (passed to tool configs)",
    )
    # Removed per-type var flags. Use generic var references at runtime.
    return p.parse_args()


def main() -> None:  # pragma: no cover
    args = _parse_args()
    generate_live_toolshed_config(
        output=args.output,
        router_name=args.router_name,
        namespace=args.namespace,
        timeout=args.timeout,
        include_code_executor=args.include_code_executor,
        use_image_by_index=args.use_image_by_index,
        trace_project=args.trace_project,
        trace_experiment=args.trace_experiment,
    )


if __name__ == "__main__":
    main() 