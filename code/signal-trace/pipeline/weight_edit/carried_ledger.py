"""Carried-loss cell ledger: an unmatched operation keeps its last measured loss.

Reference arithmetic matches `records/development/2026-11-22-joint-loss-recheck/recheck.py`:
every registered operation cell is keyed by `(member, operation, source_event, merge)`.
At each generation `s`:
  - cells found at generation `s` contribute their fresh weighted squared loss (with
    multiple visits to the same `(member, operation, source_event, merge)` summed,
    matching fixed donor-support mass split across visits);
  - cells seen in any earlier generation `< s` and absent at generation `s` are charged
    the weighted squared loss they last had when found (`carried_charge`).

Losing correspondence therefore cannot lower `carried_total`. If a lost cell is found
again at a later generation, its carried record updates to its newest measured value.
"""

from collections import Counter, defaultdict
import math

FORMAT = 'carried-cell-ledger/1'


def _cell_key(row):
    return (str(row['member']), str(row['operation']), int(row['source_event']), int(row['merge']))


def _validate_nonnegative_finite(value, label):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f'Carried ledger requires finite nonnegative {label}, got {value!r}')
    return float(value)


class CarriedLedger:
    """Lineage ledger tracking found and unmatched operation cells across generations."""

    def __init__(self, *, last_seen=None, roles=None, history=None):
        self._last_seen = dict(last_seen or {})
        self._roles = dict(roles or {})
        self._history = list(history or [])

    @property
    def cells_ever_registered(self):
        return len(self._last_seen)

    @property
    def history(self):
        return tuple(self._history)

    @property
    def last_generation(self):
        return None if not self._history else int(self._history[-1]['generation'])

    def _apply(self, generation, found_cells, *, anchor_loss=0.0):
        anchor = _validate_nonnegative_finite(anchor_loss, 'anchor_loss')

        grouped = {}
        grouped_meta = {}
        for row in found_cells:
            key = _cell_key(row)
            role = str(row['role'])
            op_key = (key[0], key[1])
            prior_role = self._roles.get(op_key)
            if prior_role is not None and prior_role != role:
                raise ValueError(f'Operation {op_key} changed role from {prior_role!r} to {role!r}')
            self._roles[op_key] = role
            loss = _validate_nonnegative_finite(row['weighted_loss'], f'weighted_loss for {key}')
            grouped.setdefault(key, []).append(loss)
            grouped_meta[key] = {
                k: row[k] for k in ('signed_error', 'raw_squared_error')
                if k in row and row[k] is not None
            }

        now = {key: math.fsum(values) for key, values in grouped.items()}
        for key, weighted_loss in now.items():
            self._last_seen[key] = dict(
                weighted_loss=weighted_loss,
                role=self._roles[(key[0], key[1])],
                last_generation=generation,
                **grouped_meta[key],
            )

        lost_keys = [key for key in self._last_seen if key not in now]
        as_logged = math.fsum(now.values())
        carried_charge = math.fsum(self._last_seen[key]['weighted_loss'] for key in lost_keys)
        carried_total = as_logged + carried_charge

        role_logged = defaultdict(list)
        role_charge = defaultdict(list)
        role_found = Counter()
        role_lost = Counter()
        for key, value in now.items():
            role = self._roles[(key[0], key[1])]
            role_logged[role].append(value)
            role_found[role] += 1
        for key in lost_keys:
            role = self._roles[(key[0], key[1])]
            role_charge[role].append(self._last_seen[key]['weighted_loss'])
            role_lost[role] += 1

        all_roles = sorted(set(self._roles.values()))
        by_role = {}
        for role in all_roles:
            logged_r = math.fsum(role_logged[role])
            charge_r = math.fsum(role_charge[role])
            by_role[role] = dict(
                as_logged=logged_r,
                carried_charge=charge_r,
                carried=logged_r + charge_r,
                cells_found=int(role_found[role]),
                cells_lost=int(role_lost[role]),
            )

        lost_by_op = Counter()
        lost_loss_by_op = defaultdict(list)
        for key in lost_keys:
            op_key = (key[0], key[1])
            lost_by_op[op_key] += 1
            lost_loss_by_op[op_key].append(self._last_seen[key]['weighted_loss'])

        lost_operations = [
            dict(
                member=member,
                operation=operation,
                role=self._roles[(member, operation)],
                cells=int(lost_by_op[(member, operation)]),
                charged=math.fsum(lost_loss_by_op[(member, operation)]),
            )
            for (member, operation) in sorted(
                lost_by_op,
                key=lambda k: (-math.fsum(lost_loss_by_op[k]), k[0], k[1]),
            )
        ]

        return dict(
            format=FORMAT,
            generation=generation,
            anchor_loss=anchor,
            as_logged=as_logged,
            carried_charge=carried_charge,
            carried_total=carried_total,
            combined_differentiated=anchor + as_logged,
            combined_carried=anchor + carried_total,
            cells_found=len(now),
            cells_lost=len(lost_keys),
            cells_ever_registered=len(self._last_seen),
            by_role=by_role,
            lost_operations=lost_operations,
        )

    def update(self, generation, found_cells, *, anchor_loss=0.0):
        """Record generation `generation`'s found cells and compute carried totals.

        `found_cells` is an iterable of dicts with keys:
          member, operation, role, source_event, merge, weighted_loss
        Optional diagnostic keys (e.g., `signed_error`, `raw_squared_error`) are kept on
        the cell's latest record when present.
        `anchor_loss` is an optional always-complete scalar (such as whole-trace `L_trace`)
        reported separately and summed into `combined_differentiated` / `combined_carried`.
        """
        if type(generation) is not int or generation < 0:
            raise ValueError(f'Generation must be a nonnegative integer, got {generation!r}')
        if self._history and generation <= self._history[-1]['generation']:
            raise ValueError(
                f"Generation {generation} is not strictly greater than last recorded {self._history[-1]['generation']}"
            )
        snapshot = self._apply(generation, found_cells, anchor_loss=anchor_loss)
        self._history.append(snapshot)
        return snapshot

    def resume_baseline(self, found_cells, *, anchor_loss=0.0):
        """Measure a continuation's restored generation-0 baseline against carried lineage state.

        Preserves every previously registered cell and its carried charge without advancing
        the cumulative lineage generation counter so subsequent updates record monotonically
        at `last_generation + local_step`.
        """
        if not self._history:
            raise ValueError('Cannot resume baseline on an empty CarriedLedger')
        base_generation = int(self._history[-1]['generation'])
        snapshot = self._apply(base_generation, found_cells, anchor_loss=anchor_loss)
        snapshot['local_generation'] = 0
        snapshot['resumed_baseline'] = True
        return snapshot

    def to_dict(self):
        return dict(
            format=FORMAT,
            cells_ever_registered=len(self._last_seen),
            cells=[
                dict(
                    member=key[0],
                    operation=key[1],
                    source_event=key[2],
                    merge=key[3],
                    **meta,
                )
                for key, meta in sorted(self._last_seen.items())
            ],
            history=list(self._history),
        )

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or payload.get('format') != FORMAT:
            raise ValueError(f'Expected a {FORMAT} ledger payload')
        last_seen = {}
        roles = {}
        for row in payload.get('cells', ()):
            key = _cell_key(row)
            role = str(row['role'])
            roles[(key[0], key[1])] = role
            last_seen[key] = dict(
                weighted_loss=_validate_nonnegative_finite(row['weighted_loss'], f'weighted_loss for {key}'),
                role=role,
                last_generation=int(row['last_generation']),
                **{k: row[k] for k in ('signed_error', 'raw_squared_error') if k in row and row[k] is not None},
            )
        return cls(last_seen=last_seen, roles=roles, history=payload.get('history', ()))
