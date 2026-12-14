"""JevBench wrapper for one extracted, pinned Decision Forge serving bundle."""

import time


class ForgeAdapter:
    name = "decision-forge-single"
    price_input_per_m = None
    price_output_per_m = None
    cost_basis = "self_hosted_gpu"

    def __init__(self, engine):
        self.engine = engine
        self.model = f"forge-{engine.model}"

    def reserve_estimate(self, task):
        return None

    def run(self, task):
        from jevbench.adapters.base import DecisionResult, build_question
        from jevbench.scoring import validate_probs

        started = time.perf_counter()
        try:
            q = build_question(task)
            if q["type"] in ("choice", "score") and not q.get("criteria"):
                q["criteria"] = list(task.labels)
            request = dict(state=task.state, question=q)
            probs = validate_probs(self.engine.predict(request), task.labels)
            return DecisionResult(
                adapter=self.name,
                model=self.model,
                ok=True,
                probs=probs,
                probs_source="native",
                latency_s=time.perf_counter() - started,
                request_body=request,
                raw=dict(probs=probs),
            )
        except Exception as exc:
            return DecisionResult(
                adapter=self.name,
                model=self.model,
                ok=False,
                error=type(exc).__name__,
                latency_s=time.perf_counter() - started,
            )
