"""Reproducible Phase II benchmark and visualization generator."""
import csv, json, statistics, math
from pathlib import Path
import matplotlib.pyplot as plt
from model import build_problem
from search import (bfs, dfs, ucs, ids, greedy_best_first, a_star,
                    hill_climbing, simulated_annealing, genetic_algorithm)

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = list(range(10, 20))

def run_once(fn, problem, seed=None):
    return fn(problem) if seed is None else fn(problem, seed=seed)

def normalize(values):
    lo, hi = min(values), max(values)
    return [0.0 if hi == lo else (v-lo)/(hi-lo) for v in values]

def main():
    p = build_problem()
    fixed = [
        ("BFS", bfs), ("DFS", dfs), ("UCS", ucs), ("IDS", ids),
        ("Greedy Best-First", lambda x: greedy_best_first(x, "manhattan")),
        ("A*", lambda x: a_star(x, "manhattan")),
    ]
    local = [
        ("Hill Climbing", hill_climbing),
        ("Simulated Annealing", simulated_annealing),
        ("Genetic Algorithm", genetic_algorithm),
    ]
    rows = []
    representative = {}
    for name, fn in fixed:
        r = fn(p); representative[name] = r
        rows.append(dict(algorithm=name, best_cost=r.cost, average_cost=r.cost,
                         worst_cost=r.cost, runtime_ms=r.runtime_ms,
                         generated=r.generated, expanded=r.expanded,
                         max_frontier=r.max_frontier, successful_runs=1,
                         runs=1, optimality=("Yes" if name in ("UCS","A*") else "No"),
                         completeness="Yes"))
    local_summary = {}
    for name, fn in local:
        results = [fn(p, seed=seed) for seed in SEEDS]
        costs = [r.cost for r in results if r.path]
        if not costs:
            best = min(results, key=lambda r: r.runtime_ms)
            representative[name] = best
            rows.append(dict(algorithm=name,best_cost="",average_cost="",worst_cost="",
                runtime_ms=statistics.mean(r.runtime_ms for r in results),
                generated=round(statistics.mean(r.generated for r in results)),
                expanded=round(statistics.mean(r.expanded for r in results)),
                max_frontier=round(statistics.mean(r.max_frontier for r in results)),
                successful_runs=0,runs=len(SEEDS),optimality="No",completeness="No"))
            continue
        best_r = min((r for r in results if r.path), key=lambda r:r.cost)
        representative[name] = best_r
        local_summary[name] = {
            "best": min(costs), "average": statistics.mean(costs),
            "worst": max(costs), "runs": len(SEEDS),
            "successful_runs": len(costs),
            "mean_runtime_ms": statistics.mean(r.runtime_ms for r in results),
            "mean_generated": statistics.mean(r.generated for r in results),
            "mean_expanded": statistics.mean(r.expanded for r in results),
            "mean_frontier": statistics.mean(r.max_frontier for r in results),
            "convergence": best_r.history,
        }
        rows.append(dict(algorithm=name,best_cost=min(costs),
            average_cost=round(statistics.mean(costs),2),worst_cost=max(costs),
            runtime_ms=round(statistics.mean(r.runtime_ms for r in results),4),
            generated=round(statistics.mean(r.generated for r in results)),
            expanded=round(statistics.mean(r.expanded for r in results)),
            max_frontier=round(statistics.mean(r.max_frontier for r in results)),
            successful_runs=len(costs),runs=len(SEEDS),optimality="No",
            completeness="Yes (connected map; stochastic)"))
    # Run both heuristics for Greedy and A*, preserving individual measurements.
    heuristic_rows=[]
    heuristic_results={}
    for algorithm, fn in (("Greedy Best-First",greedy_best_first),("A*",a_star)):
        for heuristic in ("manhattan","euclidean"):
            r=fn(p,heuristic)
            heuristic_results[f"{algorithm} ({heuristic.title()})"]=r
            heuristic_rows.append(dict(algorithm=algorithm,heuristic=heuristic,
                cost=r.cost,generated=r.generated,expanded=r.expanded,
                max_frontier=r.max_frontier,runtime_ms=round(r.runtime_ms,4)))
    # Rank canonical nine by normalized solution cost (50%), runtime (20%),
    # peak frontier (20%), and expanded nodes (10%). Optimality is disclosed,
    # but rank is a practical measured score rather than a proof of quality.
    costs=[float(x["average_cost"]) if x["average_cost"] not in ("",None) else 1e9 for x in rows]
    times=[float(x["runtime_ms"]) for x in rows]
    mem=[float(x["max_frontier"]) for x in rows]
    expanded=[float(x["expanded"]) for x in rows]
    scores=[]
    for i,row in enumerate(rows):
        score=(.50*normalize(costs)[i]+.20*normalize(times)[i]+
               .20*normalize(mem)[i]+.10*normalize(expanded)[i])
        scores.append(score)
    order=sorted(range(len(rows)),key=lambda i:scores[i])
    ranks={idx:rank+1 for rank,idx in enumerate(order)}
    for i,row in enumerate(rows):
        row["rank"]=ranks[i]; row["score_lower_is_better"]=round(scores[i],4)
    rows.sort(key=lambda x:x["rank"])
    with (OUT/"algorithm_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (OUT/"heuristic_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(heuristic_rows[0]));w.writeheader();w.writerows(heuristic_rows)
    (OUT/"benchmark_summary.json").write_text(json.dumps({
        "seed_values":SEEDS,"ranking_rule":"50% average path cost, 20% mean runtime, 20% max frontier, 10% expanded nodes; lower is better",
        "ranking":rows,"local_search":local_summary,
        "heuristic_comparison":heuristic_rows
    },indent=2))
    # Explored-state and path visualizations for informed search.
    for name,r in heuristic_results.items():
        grid=[[0 for _ in range(p.size)] for _ in range(p.size)]
        for a in p.expensive: grid[a[0]][a[1]]=1
        for a in r.explored: grid[a[0]][a[1]]=2
        for a in p.walls: grid[a[0]][a[1]]=3
        for a in r.path: grid[a[0]][a[1]]=4
        grid[p.start[0]][p.start[1]]=5;grid[p.goal[0]][p.goal[1]]=6
        plt.figure(figsize=(7,7));plt.imshow(grid,interpolation="nearest")
        plt.title(f"{name}: cost={r.cost}, expanded={r.expanded}")
        plt.xticks([]);plt.yticks([]);plt.tight_layout()
        plt.savefig(OUT/(name.lower().replace(" ","_").replace("*","astar").replace("(","").replace(")","")+"_exploration.png"),dpi=150)
        plt.close()
    # Convergence plots: best solution cost by iteration/generation, best run.
    for name,summary in local_summary.items():
        hist=summary["convergence"]
        plt.figure(figsize=(7,4));plt.plot(range(len(hist)),hist,marker=".")
        plt.xlabel("Iteration / generation");plt.ylabel("Best path cost")
        plt.title(f"{name} convergence (best of 10 seeded runs)")
        plt.grid(True,alpha=.25);plt.tight_layout()
        plt.savefig(OUT/(name.lower().replace(" ","_")+"_convergence.png"),dpi=150)
        plt.close()
    # Summary chart: rank ordered mean solution cost.
    plt.figure(figsize=(10,5))
    plt.bar([x["algorithm"] for x in rows],
            [float(x["average_cost"]) if x["average_cost"] not in ("",None) else 0 for x in rows])
    plt.ylabel("Average solution cost");plt.title("All nine algorithms — ranked comparison")
    plt.xticks(rotation=25,ha="right");plt.tight_layout()
    plt.savefig(OUT/"all_algorithms_summary.png",dpi=160);plt.close()
    print("Ranked results:")
    for r in rows: print(r["rank"],r["algorithm"],r["average_cost"],r["runtime_ms"],r["max_frontier"])
    print("Outputs saved to",OUT)

if __name__=="__main__": main()
