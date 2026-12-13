# agent_138564_137896_c4: C4 agent (Python)

| File | What it does |
|---|---|
| `C4_pClient.py` | The agent: exploration with camera, encoders and ground sensors (no GPS), targets, return to the start and shortest tour |
| `setup.sh` | Required by the assignment. Plain Python, nothing to build |
| `score.sh`, `tools/score.py` | Scores of the last run |

The agent writes in its own folder: `mapping.map` (map with the target numbers), `planning.out` (copy of the same map) and `planning.path` (closed path through all targets). They are updated during the run and saved before `FinalTime`.

## Scores

Put this folder's files in `webots/controllers/C4_pClient`, run the simulation, then:

```bash
./score.sh
```

It runs the commands of the assignment (from the `C3_supervisor` directory). Without `gawk` it uses `tools/score.py`, which computes the same scores:

```bash
gawk -f mapping_score.awk planning.out ../C4_pClient/mapping.map
gawk -f mapping_score.awk planning.out planning.out
gawk -f planning_score.awk planning.out ../C4_pClient/planning.path
```
