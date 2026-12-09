#!/usr/bin/env python3
"""Camera45 conveyor supervisor with strict can reservation protocol.

Proposal-weak copy of conveyor_supervisor_c4: CAM45_CAN_TRACE=1 adds the log lines the can check reads (TRACE, READY pose,
tipped, lost; format of conveyor_supervisor_v13). Log only, no change to the scene.
Appendix A1: with a seed, cans closer than PICK_GAP behind the stopped lead are moved back before READY (_space_behind of
conveyor_supervisor_v13). Unseeded runs are unchanged."""

from __future__ import annotations

import json
import math
import os
import random
from typing import Any

from controller import Supervisor

FRONT_SPEED = -0.50
BACK_SPEED = 0.0

PICK_ZONE_X = 0.0
PICK_ZONE_Y = 0.65
PICK_ZONE_TOLERANCE = 0.018
PICK_ZONE_Y_TOLERANCE = 0.12

FRONT_SPAWN_X0 = 0.60
FRONT_SPAWN_SPACING = 0.30
FRONT_SPAWN_Z = 0.15
# May18 v3: place recycled cans at TAIL (far X) to avoid crowding pick zone.
# Initial 10 cans spawn at 0.60, 0.90, ..., 3.30. Recycle at 3.50+ extends tail.
RECYCLE_SPAWN_X_MIN = 0.60            # nearest acceptable recycle position
RECYCLE_SPAWN_X_MAX = 3.80            # furthest acceptable (was 2.50)
RECYCLE_SPAWN_X_FALLBACK = 4.00       # forced-recycle position when no clear slot
RECYCLE_SPAWN_SCAN_STEP = 0.05
RECYCLE_SPAWN_CLEARANCE = 0.15        # slightly looser (was 0.12) to avoid near-misses
UPRIGHT_ROTATION = [0.0, 0.0, 1.0, 0.0]
# C4 rerun, dev world only: CAM45_CONVEYOR_SEED, ported from the thesis repo (2.Exp commit 9851e84,
# conveyor_supervisor_may18). Unset seed = supp behaviour. With a seed: initial queue x +-SEED_LANE_JITTER,
# recycle scan starts up to SEED_RECYCLE_JITTER nearer, optional random yaw about the vertical axis
# (CAM45_CONVEYOR_SEED_YAW=1; off by default). y, z, belt speed and the recycle clearance are untouched.
SEED_LANE_JITTER = 0.05
SEED_RECYCLE_JITTER = 0.30
SEED_YAW = os.environ.get("CAM45_CONVEYOR_SEED_YAW", "0") != "0"  # off: yaw drawn but not applied (same x layout)
PLACE_ZONE_Y = -0.65
PLACE_ZONE_Y_TOLERANCE = 0.25
RECYCLE_EVERY_PLACE = 3
PICK_GAP = 0.20  # appendix A1: min gap next can - lead at READY, seeded runs only

CAN_STATUS_FILE = "/tmp/cam45_can_status.json"
PICK_COMPLETE_FILE = "/tmp/cam45_pick_complete.txt"
PLACE_COMPLETE_FILE = "/tmp/cam45_place_complete.txt"
CAN_CLAIM_FILE = "/tmp/cam45_can_claim.json"
INVALID_SUPPLY_FILE = "/tmp/cam45_invalid_supply.json"
EPISODE_ABORT_FILE = "/tmp/cam45_episode_abort.json"
EPISODE_DONE_FILE = "/tmp/cam45_episode_done.txt"


def _speed_field(supervisor: Supervisor, def_name: str) -> Any:
    node = supervisor.getFromDef(def_name)
    if node is None:
        raise RuntimeError(f"{def_name} not found")
    field = node.getField("speed")
    if field is None:
        raise RuntimeError(f"{def_name}.speed field not found")
    return field


class Product:
    def __init__(self, name: str, node: Any, index: int) -> None:
        self.name = name
        self.node = node
        self.translation = node.getField("translation")
        self.rotation = node.getField("rotation")
        self.index = index

    def position(self) -> list[float]:
        return self.translation.getSFVec3f()

    def reset_to_front_lane(self, dx: float = 0.0, rotation: list[float] = UPRIGHT_ROTATION) -> None:
        x_value = FRONT_SPAWN_X0 + FRONT_SPAWN_SPACING * self.index + dx
        self.translation.setSFVec3f([x_value, PICK_ZONE_Y, FRONT_SPAWN_Z])
        self.rotation.setSFRotation(rotation)
        self.node.resetPhysics()


class ConveyorSupervisor:
    def __init__(self) -> None:
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())
        self.front_speed = _speed_field(self.supervisor, "FRONT_CONVEYOR")
        self.back_speed = _speed_field(self.supervisor, "BACK_CONVEYOR")
        self.products = self._discover_products()

        self.teleport_eval = os.environ.get("CAM45_TELEPORT_EVAL", "0") != "0"
        self.teleport_on_start = os.environ.get("CAM45_TELEPORT_ON_START", "0") != "0"
        self.teleport_on_place_complete = os.environ.get("CAM45_TELEPORT_ON_PLACE_COMPLETE", "0") != "0"
        self.teleport_on_invalid_supply = os.environ.get("CAM45_TELEPORT_ON_INVALID_SUPPLY", "1") != "0"
        seed = os.environ.get("CAM45_CONVEYOR_SEED", "")
        self.rng = random.Random(int(seed)) if seed else None
        self.front_running = False
        self.can_at_zone = False
        self._ready_token = 0
        self._reserved_can = ""
        self._reserved_token = -1
        self._reserved_episode = -1
        self._teleport_cursor = 0

        self._place_count_since_recycle = 0
        self._recycle_unlocked = False
        self.can_trace = os.environ.get("CAM45_CAN_TRACE", "0") != "0"
        self._steps = 0

        if not self.products:
            raise RuntimeError("No PRODUCT nodes found")

        self._clear_ipc()
        for product in self.products:
            if self.rng:
                product.reset_to_front_lane(self.rng.uniform(-SEED_LANE_JITTER, SEED_LANE_JITTER), self._upright())
            else:
                product.reset_to_front_lane()

        self.back_speed.setSFFloat(BACK_SPEED)
        if self.teleport_eval and self.teleport_on_start:
            self._set_front(False, "startup_teleport")
            self._teleport_next_can("startup")
        else:
            self._set_front(True, "startup")

        print(
            f"[Cam45-Conveyor] products={len(self.products)} front_speed={FRONT_SPEED:.2f} "
            f"teleport_eval={int(self.teleport_eval)}",
            flush=True,
        )
        if self.rng:
            print(f"[Cam45-Conveyor] dev seed={seed} yaw={int(SEED_YAW)}", flush=True)

    def _upright(self) -> list[float]:
        if not self.rng:
            return UPRIGHT_ROTATION
        yaw = self.rng.uniform(0.0, 2 * math.pi)
        return [0.0, 0.0, 1.0, yaw if SEED_YAW else 0.0]

    def _discover_products(self) -> list[Product]:
        products = []
        misses = 0
        index = 1
        while index <= 100 and misses < 5:
            name = "PRODUCT" if index == 1 else f"PRODUCT_{index}"
            node = self.supervisor.getFromDef(name)
            if node is None:
                misses += 1
                index += 1
                continue
            products.append(Product(name, node, index - 1))
            misses = 0
            index += 1
        return products

    def _clear_ipc(self) -> None:
        for path in (
            CAN_STATUS_FILE,
            PICK_COMPLETE_FILE,
            PLACE_COMPLETE_FILE,
            CAN_CLAIM_FILE,
            INVALID_SUPPLY_FILE,
            EPISODE_ABORT_FILE,
            EPISODE_DONE_FILE,
        ):
            if os.path.exists(path):
                os.remove(path)

    def _set_front(self, running: bool, reason: str) -> None:
        self.front_speed.setSFFloat(FRONT_SPEED if running else 0.0)
        if self.front_running != running:
            state = "RUN" if running else "STOP"
            print(f"[Cam45-Conveyor] {state} front reason={reason}", flush=True)
        self.front_running = running

    def _clear_reservation(self) -> None:
        self._reserved_can = ""
        self._reserved_token = -1
        self._reserved_episode = -1

    def _lead_product(self) -> tuple[Product | None, list[float] | None]:
        best_product = None
        best_position = None
        best_distance = float("inf")
        for product in self.products:
            pos = product.position()
            if abs(pos[1] - PICK_ZONE_Y) > PICK_ZONE_Y_TOLERANCE:
                continue
            distance = abs(pos[0] - PICK_ZONE_X)
            if distance < best_distance:
                best_product = product
                best_position = pos
                best_distance = distance
        return best_product, best_position

    def _cleanup_mid_air_residuals(self) -> None:
        """Reset only genuinely misplaced objects (mid-air, off-table, etc.)
        
        Strict detection: only reset if z is clearly abnormal (< 0.08 or > 0.50)
        or y is far from both pick zone and place zone.
        """
        for product in self.products:
            pos = product.position()
            x, y, z = pos[0], pos[1], pos[2]
            
            # Abnormal z: mid-air (> 0.50) or fallen below table (< 0.08)
            z_is_abnormal = z < 0.08 or z > 0.50
            
            # Abnormal y: far from both pick zone (0.65) and place zone (-0.65)
            y_dist_from_pick = abs(y - PICK_ZONE_Y)
            y_dist_from_place = abs(y - PLACE_ZONE_Y)
            y_is_abnormal = y_dist_from_pick > 0.35 and y_dist_from_place > 0.35
            
            # Only cleanup if genuinely misplaced
            if z_is_abnormal or y_is_abnormal:
                reset_x = FRONT_SPAWN_X0 + FRONT_SPAWN_SPACING * product.index
                print(
                    f"[Cam45-Conveyor] CLEANUP_RESIDUAL {product.name} from pos=({x:.3f}, {y:.3f}, {z:.3f}) "
                    f"-> reset x={reset_x:.3f}",
                    flush=True,
                )
                product.translation.setSFVec3f([reset_x, PICK_ZONE_Y, FRONT_SPAWN_Z])
                product.rotation.setSFRotation(UPRIGHT_ROTATION)
                product.node.resetPhysics()

    def _teleport_next_can(self, reason: str) -> None:
        if not self.products:
            return
        # Clean up mid-air residuals before spawning new can
        self._cleanup_mid_air_residuals()

        product = self.products[self._teleport_cursor % len(self.products)]
        self._teleport_cursor += 1
        product.translation.setSFVec3f([PICK_ZONE_X, PICK_ZONE_Y, FRONT_SPAWN_Z])
        product.rotation.setSFRotation(UPRIGHT_ROTATION)
        product.node.resetPhysics()

        self.can_at_zone = True
        self._ready_token += 1
        self._clear_reservation()
        self._set_front(False, f"teleport_{reason}")
        print(
            f"[Cam45-Conveyor] TELEPORT reason={reason} chosen={product.name} cursor={self._teleport_cursor} token={self._ready_token}",
            flush=True,
        )

    def _write_status(self, lead: Product | None, pos: list[float] | None) -> None:
        payload = {
            "CAN_AT_ZONE": self.can_at_zone,
            "lead": lead.name if lead is not None else "",
            "x": pos[0] if pos is not None else 999.0,
            "y": pos[1] if pos is not None else 999.0,
            "z": pos[2] if pos is not None else 999.0,
            "front_running": self.front_running,
            "ready_token": self._ready_token,
            "reserved_can": self._reserved_can,
            "reserved_token": self._reserved_token,
            "reserved_episode": self._reserved_episode,
            "teleport_eval": int(self.teleport_eval),
        }
        with open(CAN_STATUS_FILE, "w", encoding="utf-8") as file:
            json.dump(payload, file)

    def _consume_event(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        try:
            os.remove(path)
        except OSError:
            pass
        return True

    def _consume_pick_complete(self) -> bool:
        return self._consume_event(PICK_COMPLETE_FILE)

    def _consume_place_complete(self) -> bool:
        return self._consume_event(PLACE_COMPLETE_FILE)

    def _consume_invalid_supply(self) -> bool:
        return self._consume_event(INVALID_SUPPLY_FILE)

    def _consume_episode_done(self) -> bool:
        return self._consume_event(EPISODE_DONE_FILE)

    def _consume_episode_abort(self) -> bool:
        return self._consume_event(EPISODE_ABORT_FILE)

    def _consume_claim(self, lead: Product | None, at_zone: bool) -> None:
        if not os.path.exists(CAN_CLAIM_FILE):
            return

        payload = {}
        try:
            with open(CAN_CLAIM_FILE, "r", encoding="utf-8") as file:
                payload = json.load(file)
        except Exception:
            payload = {}
        finally:
            try:
                os.remove(CAN_CLAIM_FILE)
            except OSError:
                pass

        req_can = str(payload.get("can_id", ""))
        req_episode = int(payload.get("episode", -1))
        req_token = int(payload.get("token", self._ready_token))

        print(
            f"[Cam45-Conveyor] CLAIM req_can={req_can} req_token={req_token} lead={(lead.name if lead is not None else '')} "
            f"ready={self._ready_token} reserved={self._reserved_can}:{self._reserved_token} cursor={self._teleport_cursor} "
            f"at_zone={int(at_zone)} ep={req_episode}",
            flush=True,
        )

        if not at_zone or lead is None:
            print("[Cam45-Conveyor] claim rejected: can not at zone", flush=True)
            return
        if req_can != lead.name:
            print(
                f"[Cam45-Conveyor] claim rejected: requested={req_can} lead={lead.name}",
                flush=True,
            )
            return
        if req_token != self._ready_token:
            print(
                f"[Cam45-Conveyor] claim rejected: token={req_token} expected={self._ready_token}",
                flush=True,
            )
            return

        self._reserved_can = lead.name
        self._reserved_token = self._ready_token
        self._reserved_episode = req_episode
        self._set_front(False, "CAN_RESERVED")
        print(
            f"[Cam45-Conveyor] claim accepted can={lead.name} token={self._ready_token} ep={req_episode}",
            flush=True,
        )

    def _front_lane_positions(self) -> list[float]:
        x_values = []
        for product in self.products:
            pos = product.position()
            if abs(pos[1] - PICK_ZONE_Y) <= PICK_ZONE_Y_TOLERANCE:
                x_values.append(pos[0])
        return x_values

    def _pick_recycle_spawn_x(self, front_positions: list[float]) -> float | None:
        # May18 v3: scan from TAIL (high X) downward — place recycled cans at far
        # end of queue to avoid crowding pick zone (was scanning from front, causing
        # "chen" issue where new cans inserted between queued cans).
        spawn_x = RECYCLE_SPAWN_X_MAX - (self.rng.uniform(0.0, SEED_RECYCLE_JITTER) if self.rng else 0.0)
        while spawn_x >= RECYCLE_SPAWN_X_MIN - 1e-9:
            blocked = any(abs(pos_x - spawn_x) < RECYCLE_SPAWN_CLEARANCE for pos_x in front_positions)
            if not blocked:
                return spawn_x
            spawn_x -= RECYCLE_SPAWN_SCAN_STEP
        return None

    def _recycle_one_can_to_front(self) -> None:
        candidate = None
        best_place_score = float("inf")
        for product in self.products:
            pos = product.position()
            if abs(pos[1] - PLACE_ZONE_Y) <= PLACE_ZONE_Y_TOLERANCE:
                score = abs(pos[1] - PLACE_ZONE_Y)
                if score < best_place_score:
                    candidate = product
                    best_place_score = score

        if candidate is None:
            best_dist = -1.0
            for product in self.products:
                pos = product.position()
                dist = abs(pos[1] - PICK_ZONE_Y)
                if dist > best_dist:
                    best_dist = dist
                    candidate = product

        if candidate is None:
            print("[Cam45-Conveyor] recycle skipped: no suitable can", flush=True)
            return

        front_positions = self._front_lane_positions()
        spawn_x = self._pick_recycle_spawn_x(front_positions)
        forced = False
        if spawn_x is None:
            # May18: forced-recycle fallback. Better to interpenetrate briefly
            # than leave conveyor empty (which causes wait_can_timeout cascade).
            spawn_x = RECYCLE_SPAWN_X_FALLBACK
            forced = True
            print(
                f"[Cam45-Conveyor] recycle FORCED (no clear slot) -> x={spawn_x:.3f} "
                f"front_positions={[round(p,2) for p in front_positions]}",
                flush=True,
            )

        candidate.translation.setSFVec3f([spawn_x, PICK_ZONE_Y, FRONT_SPAWN_Z])
        candidate.rotation.setSFRotation(self._upright())
        candidate.node.resetPhysics()
        tag = "FORCED" if forced else "ok"
        print(
            f"[Cam45-Conveyor] recycled {candidate.name} -> x={spawn_x:.3f} [{tag}] after {RECYCLE_EVERY_PLACE} places",
            flush=True,
        )

    def _on_place_complete(self) -> None:
        if self._recycle_unlocked:
            self._recycle_one_can_to_front()
            return

        self._place_count_since_recycle += 1
        if self._place_count_since_recycle >= RECYCLE_EVERY_PLACE:
            self._recycle_unlocked = True
            self._recycle_one_can_to_front()

    def _trace(self) -> None:
        near = []
        for p in self.products:
            q = p.position()
            if q[0] < 0.6 and abs(q[1] - PICK_ZONE_Y) < 0.35:
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, p.node.getOrientation()[8]))))
                near.append(f"{p.name}:{q[0]:.3f},{q[1]:.3f},{q[2]:.3f},{tilt:.0f}")
        print(f"[Cam45-Conveyor] TRACE s={self._steps} " + " ".join(near), flush=True)

    def _space_behind(self, lead: Product, lead_x: float) -> None:
        """Cans behind the lead in the pick lane, nearest first, pushed back to PICK_GAP from the one ahead."""
        prev = lead_x
        moved = False
        behind = [p for p in self.products if p is not lead and abs(p.position()[1] - PICK_ZONE_Y) <= PICK_ZONE_Y_TOLERANCE
                  and p.position()[0] > lead_x]
        for p in sorted(behind, key=lambda p: p.position()[0]):
            x = p.position()[0]
            if x - prev >= PICK_GAP:
                break
            q = p.position()
            p.translation.setSFVec3f([prev + PICK_GAP, q[1], q[2]])
            p.node.resetPhysics()
            print(f"[Cam45-Conveyor] SPACED {p.name} x={x:.3f} -> {prev + PICK_GAP:.3f} gap was {x - prev:.3f}", flush=True)
            prev, moved = prev + PICK_GAP, True
        if moved and self.can_trace:
            self._trace()

    def step(self) -> None:
        self._steps += 1
        if self.can_trace and self._steps % 4 == 0:
            self._trace()
        lead, pos = self._lead_product()
        at_zone = pos is not None and abs(pos[0] - PICK_ZONE_X) <= PICK_ZONE_TOLERANCE

        if at_zone and not self.can_at_zone:
            self.can_at_zone = True
            self._ready_token += 1
            self._clear_reservation()
            self._set_front(False, "can_at_zone")
            if lead is not None and pos[2] < 0.23 and self.rng:
                self._space_behind(lead, pos[0])
            if lead is not None and self.can_trace:
                tipped = sum(p.node.getOrientation()[8] < math.cos(math.radians(20)) for p in self.products
                             if abs(p.position()[1] - PICK_ZONE_Y) <= PICK_ZONE_Y_TOLERANCE)
                lost = sum(q[2] < 0.08 or (abs(q[1] - PICK_ZONE_Y) > 0.35 and abs(q[1] - PLACE_ZONE_Y) > 0.35)
                           for q in (p.position() for p in self.products))
                print(
                    f"[Cam45-Conveyor] READY can={lead.name} token={self._ready_token} "
                    f"pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) tipped={tipped} lost={lost}",
                    flush=True,
                )
            elif lead is not None:
                print(
                    f"[Cam45-Conveyor] READY can={lead.name} token={self._ready_token}",
                    flush=True,
                )

        elif not at_zone and self.can_at_zone:
            self.can_at_zone = False
            self._clear_reservation()

        self._consume_claim(lead, at_zone)

        if self._consume_invalid_supply():
            print(
                f"[Cam45-Conveyor] INVALID_SUPPLY ready={self._ready_token} reserved={self._reserved_can}:{self._reserved_token} "
                f"cursor={self._teleport_cursor} lead={(lead.name if lead is not None else '')}",
                flush=True,
            )
            self.can_at_zone = False
            self._clear_reservation()
            if self.teleport_eval and self.teleport_on_invalid_supply:
                self._teleport_next_can("INVALID_SUPPLY")
            else:
                self._set_front(True, "INVALID_SUPPLY")

        if self._consume_episode_abort():
            print(
                f"[Cam45-Conveyor] EPISODE_ABORT ready={self._ready_token} reserved={self._reserved_can}:{self._reserved_token} "
                f"cursor={self._teleport_cursor} lead={(lead.name if lead is not None else '')}",
                flush=True,
            )
            self.can_at_zone = False
            self._clear_reservation()
            if self.teleport_eval and self.teleport_on_invalid_supply:
                self._teleport_next_can("EPISODE_ABORT")
            else:
                self._set_front(True, "EPISODE_ABORT")

        if self._consume_pick_complete():
            self.can_at_zone = False
            self._clear_reservation()
            self._set_front(False, "PICK_COMPLETE")

        if self._consume_place_complete():
            self.can_at_zone = False
            self._clear_reservation()
            if self.teleport_eval and self.teleport_on_place_complete:
                self._teleport_next_can("PLACE_COMPLETE")
            else:
                self._on_place_complete()
                self._set_front(True, "PLACE_COMPLETE")

        # Paper May18 — supply safeguard: on EPISODE_DONE, ensure supply for next episode
        if self._consume_episode_done():
            if not at_zone:
                print(
                    f"[Cam45-Conveyor] EPISODE_DONE no can at zone → force-recycle "
                    f"ready={self._ready_token} reserved={self._reserved_can}:{self._reserved_token}",
                    flush=True,
                )
                self._clear_reservation()
                if self.teleport_eval:
                    self._teleport_next_can("EPISODE_DONE")
                else:
                    self._recycle_one_can_to_front()
                    self._set_front(True, "EPISODE_DONE")

        self._write_status(lead, pos)

    def run(self) -> None:
        while self.supervisor.step(self.timestep) != -1:
            self.step()


if __name__ == "__main__":
    ConveyorSupervisor().run()
