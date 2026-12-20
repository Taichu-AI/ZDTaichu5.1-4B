# Base evaluation

Standalone evaluation of a trained model with the recovery mode's original Actor
harness. Reuse its prompts, persistent Python cells, Physical tools and native
verdict. Never call run_campaign, Judge, Debugger, skill learning, or archive
recovery from this mode. Keep base output separate from data-generation runs.

Use an explicit hashed runtime and record Actor source hashes. Freeze the harness
source before a batch; do not edit code being used by running evaluations.
Infrastructure failures are unscored; ordinary native failures remain failures.
Do not change model, budgets or sample selection during an evaluation. Store
credentials, weights, simulator assets, videos and episode outputs outside Git.
