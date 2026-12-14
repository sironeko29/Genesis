"""Extension boundary: interventions are applied only between rollout blocks."""
from dataclasses import dataclass, asdict

@dataclass
class ExperimentEvent:
    tick: int
    kind: str
    payload: dict

class EventLog:
    def __init__(self): self.entries = []
    def record(self,tick,kind,**payload):
        self.entries.append(asdict(ExperimentEvent(tick,kind,payload)))
