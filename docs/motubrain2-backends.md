# Check a Motubrain backend against its checkpoint

Use a complete model snapshot pinned to a Hub commit. The RWI policy server selects its profile from the snapshot and checks the loaded action codec before listening. Send a raw task instruction in the RWI session. Its adapter renders the checkpoint's prompt once, immediately before passing the observation to the native processor.

## Direct backend requests

SGLang and vLLM accept final encoder text in the observation's `prompt` field. LeRobot accepts final text in `batch["task"]`. For these direct interfaces the calling adapter owns formatting. Read the chosen embodiment's `prompt_template` and `prompt_example` from the `io_contract` object in the release’s `sampling.json`. For the supported RWI controller profiles use the same renderer as the RWI policy server:

```python
from policy.policies.motubrain2.profile import adapter_config

renderer = adapter_config("/models/pinned-release/astribot_s1_profile.json")
encoder_text = renderer.prompt(raw_instruction)
```

Choose the profile path declared by your selected checkpoint. The renderer strips outer whitespace from the raw task, then substitutes it once. It preserves internal spaces, the template's punctuation, language and newlines. Pass the rendered value directly to the backend. In particular, a four-task Astribot model can expect different text from an Astribot Base model. Simulation-only contracts document the simulator's text and action conventions alongside the example.

## Preflight on the policy host

Run in the backend environment with RWI and the Motubrain inference package on the Python path. Use the same working directory, mounted model, config file and precision that the backend will load. The SGLang check reads the pipeline JSON. If the server command uses `--mxfp8`, pass that flag to the preflight as well. The vLLM check uses its installed deploy YAML loader, including inherited options. Supply the release profile as the backend's profile so its relative statistics resolve correctly.

```bash
python -m policy.check_backend_contract sglang --model /models/serving --config /models/serving/pipeline.json --contract /models/pinned-release/sampling.json
python -m policy.check_backend_contract vllm --model /models/serving --config /models/serving/deploy.yaml --contract /models/pinned-release/sampling.json
python -m policy.check_backend_contract lerobot --model /models/lerobot-export --contract /models/pinned-release/sampling.json
```

For LeRobot, export with the checkpoint's controller profile. Pass `--mxfp8` when the policy will load its standalone MXFP8 export. The preflight compares the exported codec, copied statistics, checkpoint bytes, camera mapping, controller widths and horizon. It supports controller-profile exports and RWI-compatible contracts. Start the backend only after the command succeeds. To inspect the exact rendered text for a direct request, add `--instruction 'pick up the cup'`. A file preflight does not attest the configuration of an already running remote server.
