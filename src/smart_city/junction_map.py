# -*- coding: utf-8 -*-
"""Bo nho cac nga ba va nhanh duong trong he toa do odometry cua luot chay."""

import math


class JunctionMap(object):
    """Gom cac lan tiep can cung nga ba va luu trang thai nhanh theo huong co dinh."""

    MAX_JUNCTIONS = 64
    QUARTER_TURN = math.pi / 2.0

    def __init__(self):
        self.nodes = {}
        self.current_id = None
        self._incoming = None
        self._outgoing = None

    @classmethod
    def _slot(cls, yaw, reference):
        delta = math.atan2(math.sin(yaw - reference), math.cos(yaw - reference))
        return int(round(delta / cls.QUARTER_TURN)) % 4

    @classmethod
    def branch_yaw(cls, node, slot):
        yaw = node['yaw'] + slot * cls.QUARTER_TURN
        return math.atan2(math.sin(yaw), math.cos(yaw))

    @staticmethod
    def _branch(node, slot):
        return node['branches'].setdefault(slot, {'state': 'unvisited', 'to_id': None})

    def observe(self, center, yaw, open_turns):
        """Nhan dien nga ba bang vi tri, cac huong mo va ket noi da di qua."""
        current = self.nodes.get(self.current_id)
        expected = None
        if current is not None and self._outgoing is not None:
            expected = current['branches'][self._outgoing]['to_id']

        matches = []
        directions = (2,) + tuple(open_turns)
        for node in self.nodes.values():
            if math.hypot(node['x'] - center[0], node['y'] - center[1]) > 0.36:
                continue
            slot = self._slot(yaw, node['yaw'])
            if math.cos(yaw - self.branch_yaw(node, slot)) < math.cos(math.radians(25.0)):
                continue
            observed = {(slot + turn) % 4 for turn in directions}
            if len(observed.intersection(node['branches'])) >= 2:
                matches.append(node)

        node = next((n for n in matches if n['id'] == expected), None)
        if node is None and len(matches) == 1:
            node = matches[0]
        known = node is not None
        if not known:
            if len(matches) > 1 or len(self.nodes) >= self.MAX_JUNCTIONS:
                return None, False
            node = {'id': len(self.nodes) + 1, 'x': center[0], 'y': center[1],
                    'yaw': yaw, 'branches': {}}
            self.nodes[node['id']] = node

        forward = self._slot(yaw, node['yaw'])
        incoming = (forward + 2) % 4
        for turn in open_turns:
            self._branch(node, (forward + turn) % 4)
        entry = self._branch(node, incoming)
        if entry['state'] != 'blocked':
            entry['state'] = 'visited'

        new_approach = current is not node or incoming != self._incoming
        if new_approach:
            if current is not None and current is not node and self._outgoing is not None:
                exit_branch = current['branches'][self._outgoing]
                if (exit_branch['state'] != 'blocked' and entry['state'] != 'blocked'
                        and exit_branch['to_id'] in (None, node['id'])
                        and entry['to_id'] in (None, current['id'])):
                    exit_branch.update(state='visited', to_id=node['id'])
                    entry['to_id'] = current['id']
            self.current_id = node['id']
            self._incoming = incoming
            self._outgoing = None
        return node['id'], known and new_approach

    def _departure_slot(self, node, pose, incoming):
        dx, dy = pose[0] - node['x'], pose[1] - node['y']
        if not 0.20 <= math.hypot(dx, dy) <= 0.78:
            return None
        slot = self._slot(math.atan2(dy, dx), node['yaw'])
        heading = self.branch_yaw(node, slot)
        lateral = -dx * math.sin(heading) + dy * math.cos(heading)
        if slot != incoming and abs(lateral) <= 0.20 and math.cos(pose[2] - heading) >= 0.82:
            return slot
        return None

    def record_progress(self, pose):
        node = self.nodes.get(self.current_id)
        if node is None:
            return
        if self._outgoing is None:
            slot = self._departure_slot(node, pose, self._incoming)
            if slot is None:
                return
            self._outgoing = slot
        branch = self._branch(node, self._outgoing)
        if branch['state'] == 'unvisited':
            branch['state'] = 'exploring'
        heading = self.branch_yaw(node, self._outgoing)
        depth = (pose[0] - node['x']) * math.cos(heading) + (pose[1] - node['y']) * math.sin(heading)
        if depth >= 0.55 and branch['state'] == 'exploring':
            branch['state'] = 'visited'

    def return_from_blocked(self, node_id, yaw, path):
        """Danh dau nhanh cut tren vet di va khoi phuc ngu canh tai checkpoint."""
        node = self.nodes.get(node_id)
        if node is None:
            return None
        incoming = (self._slot(yaw, node['yaw']) + 2) % 4
        slot = self._outgoing if self.current_id == node_id else None
        if slot is None:
            for pose in path:
                slot = self._departure_slot(node, pose, incoming)
                if slot is not None:
                    break
        self.current_id = node_id
        self._incoming = incoming
        self._outgoing = None
        if slot is None:
            return None
        branch = self._branch(node, slot)
        branch['state'] = 'blocked'
        neighbor = self.nodes.get(branch['to_id'])
        if neighbor is not None:
            for reverse in neighbor['branches'].values():
                if reverse['to_id'] == node_id:
                    reverse['state'] = 'blocked'
        return slot

    def choose_turn(self, node_id, yaw, preferred, open_turns=None):
        """Uu tien nhanh chua di, bo nhanh bi chan va huong quay dau."""
        node = self.nodes[node_id]
        forward = self._slot(yaw, node['yaw'])
        candidates = []
        priority = {'unvisited': 0, 'exploring': 1, 'visited': 2}
        for turn in (0, -1, 1) if open_turns is None else open_turns:
            branch = node['branches'].get((forward + turn) % 4)
            if branch is not None and branch['state'] != 'blocked':
                candidates.append((priority[branch['state']], turn != preferred, abs(turn), turn))
        return min(candidates)[-1] if candidates else None
