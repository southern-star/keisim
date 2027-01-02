"""Gym-style closed-loop driving environment."""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from .config import ROUTE_PTS, ROUTE_STEP, EnvConfig, TL_RED
from .control import PlanFollower
from .expert import Expert
from .geometry import world_to_local
from .render.bev import BEVRenderer
from .render.camera import make_weather
from .render.maptex import MapTexture
from .render.meshes import StaticScene
from .render.rig import make_renderer
from .roadnet import Town
from .route import give_way_left_route, ramp_route, random_route, right_turn_route, signal_turn_route, turn_exit
from .world import World

BROWSERS = ("keiview", "next")      # renderers that live in a headless Chrome
PENALTY = {"vehicle": 0.60, "parked": 0.60, "pedestrian": 0.50, "static": 0.65, "red_light": 0.70, "off_road": 0.80, "crosswalk": 0.70,
           "bicycle": 0.50}
CW_FAIL = 1.5      # s: crosswalks at signals: the ego's front entering a zebra while someone is on its stretch of it or
#                    gets there within this long (Pedestrians.crosswalk_blocked) is a "crosswalk" infraction
REJOIN_D = 2.0     # m: reset(reroute=True): off its route, the car is on a road lane this close to it (heading its way)
REJOIN_AHEAD = 5.0  # m: ... and the route planned from there ends at a destination at least this far along that lane
GOAL_TOL = 3.0     # m: reset(stop_at_goal=True): the car arrives standing (below GOAL_STAND_V) with its centre this close
GOAL_STAND_V = 0.1  # m/s   to the destination along the route ...
GOAL_PAST = 10.0   # m: ... and the episode ends ("overshoot") when its centre gets this far past it


class TownAssets:
    def __init__(self, seed, cfg: EnvConfig, town=None):
        self.seed = seed
        self.cfg = cfg
        self.town = town if town is not None else Town(seed, cfg.town)
        self._tex = self._static = self._cams = self._bev = None

    @property
    def tex(self):
        if self._tex is None:
            self._tex = MapTexture(self.town)
        return self._tex

    @property
    def camera(self):
        return self.cameras[0]

    @property
    def cameras(self):
        """Renderers of every camera of the rig (cfg.cameras)."""
        if self._cams is None:
            self._static = StaticScene(self.town, getattr(self.cfg, "signal_heads", "large"))
            self._cams = [make_renderer(self.town, self.tex, self._static, c) for c in self.cfg.cameras]
        return self._cams

    @property
    def bev(self):
        if self._bev is None:
            self._bev = BEVRenderer(self.tex)
        return self._bev


_CACHE: "OrderedDict[tuple, TownAssets]" = OrderedDict()


def get_assets(seed, cfg: EnvConfig, max_cache=3) -> TownAssets:
    """Assets of the procedural town `seed` (cfg.town), or of an explicit Town passed in its place (Town.from_graph)."""
    town = None
    cams = tuple(map(id, cfg.cameras))
    if isinstance(seed, Town):
        town, seed = seed, seed.seed
        key = (id(town), cams, cfg.signal_heads)
    else:
        key = (int(seed), id(cfg.town), cams, cfg.signal_heads)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    a = TownAssets(seed, cfg, town)
    _CACHE[key] = a
    while len(_CACHE) > max_cache:
        _CACHE.popitem(last=False)
    return a


class KeiEnv:
    """Closed-loop environment.

    obs = {rgb, seg, speed, command, target_point, expert{path,target_speed,tl_state}, ...}
    action = [steer(-1..1), throttle(0..1), brake(0..1)]
    """

    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.follower = PlanFollower()
        self.expert = Expert(self)
        self.world = None
        self._keiview = None

    def keiview(self):
        """Lazily started KeiView (or KeiSim Next: renderer="next") renderer (one headless Chrome per env, for every
        camera of the rig)."""
        if self._keiview is None and self.cfg.renderer == "next":
            from .render.next import NextRenderer
            self._keiview = NextRenderer(self.cfg.cameras)
        if self._keiview is None:
            from .render.keiview import KeiViewRenderer
            self._keiview = KeiViewRenderer(self.cfg.camera, quality=self.cfg.keiview_quality, gl=self.cfg.keiview_gl,
                                            roads=self.cfg.keiview_roads, peds=self.cfg.keiview_peds, cameras=self.cfg.cameras)
        return self._keiview

    def close(self):
        if self._keiview is not None:
            self._keiview.close()
            self._keiview = None

    # ------------------------------------------------------------------ reset
    def reset(self, town_seed=0, episode_seed=None, route_length=None, weather=None, render=True, via_ramp=False,
              route=None, via_right=False, via_nav=False, goal=None, nav_map="town", reroute=False, map_error=None,
              map_seed=0, guide="route", stop_at_goal=False, local_map="oracle", map_memory=None, local_ground=None,
              local_see=None, via_left=False, via_signal=None, turn_end=None):
        """town_seed: a procedural town's seed, or a Town (keisim/realworld.py) to drive in. via_ramp: a route that
        takes one of the town's ramps (route.ramp_route; towns without ramps: a random route). via_right: a route
        that starts before a signalised right turn across two or more oncoming lanes (route.right_turn_route; none
        found: a random route). via_left: a route that starts before a left turn that gives way at a crossing without
        lights (route.give_way_left_route; likewise). via_signal: "left" or "right", one that starts
        before that turn at a signal with a zebra across its exit (route.signal_turn_route; likewise). turn_end: with
        via_signal, the episode ends ("success") once the car is this many m past that zebra; the world, the route and what
        the model is given are those of the whole route (navigation.NoRouteError if the town has no such turn). route: a given Route in that town instead of a random one (e.g.
        keisim/curve_course.py). via_nav: the fastest route to a random destination about route_length m away
        instead of a random walk; goal: (x, y), the fastest route from a random start to there
        (keisim/navigation.py; self.nav holds the NavRoute, None otherwise). nav_map: the map those are planned on,
        "town" (the town's own lanes), "road" (the town's own roads as a road-level map, keisim/navmap.py) or "osm" (a
        real town's OpenStreetMap data, keisim/osm_navmap.py); on the last two the trip (start, destination) is drawn
        as on the town's lanes, the same whatever the map, then planned on the map (navigation.NoRouteError if the
        map has no route). map_error, map_seed: errors put into that map (navmap.MapError, "shift=5,drop=0.1").
        guide: where the model's command and target point come from, "route" (the world's route, as always), "map"
        (the map's route, keisim/guidance.py; self.guide_log: how far that is from the world's) or "fused" (the map's
        route fitted onto what the car sees of the ground, keisim/fusion.py, navigation P4a; where the fusion finds an
        exit ahead the world does not have, the route is planned again from where the car is, self.fused_replans).
        local_map: where what the car sees of the ground comes from (keisim/localmap.py), "oracle" (the town's true
        ground where the cameras would see it), "truth" (the rig's cameras' true labels, at keyframes: KeiView's with
        their depth, or KeiSim's own renderer's on its flat ground; navigation P4c) or "model" (a model's seg and depth
        of the rig's images: local_ground, e.g. keipilot.agent.KeiPilotAgent.ground); local_see: {camera name: m},
        those cameras' labels only up to that far by their depth (localmap.cut_far; views with depth). map_memory
        (navigation P4b, keisim/memory.py; a road-level map only): a MapMemory, or the path of one (a "{town}" in it:
        the town's name): the trip is planned on the map with what is remembered put in (LearnedNavMap), a fused
        guidance starts with the junctions remembered, and (a MapMemory given) what the trip finds is remembered in it
        when the episode ends. reroute: when the car
        leaves a route to a destination (route_deviation), plan again from the road it is on instead of ending the
        episode (self.reroutes). stop_at_goal (navigation P3; a route to a destination only): the expert stops the
        car at the destination, and the episode ends there once the car stands within GOAL_TOL m of it (success) or
        when it has driven GOAL_PAST m past it ("overshoot"); route_input() then gives the distance to it. Otherwise
        the episode ends as the car passes the route's end, as always."""
        cfg = self.cfg
        self.assets = get_assets(town_seed, cfg)
        town = self.assets.town
        self.town_seed, self.episode_seed = town.seed, episode_seed
        rng = np.random.default_rng(episode_seed)
        self.rng = rng
        L = route_length if route_length is not None else rng.uniform(*cfg.route_length)
        self.nav = self.nav0 = self.trip = self._guide = None
        self.reroutes, self._reroute, self._done_before = [], bool(reroute), 0.0
        self.fused_replans = []
        self._memory = None
        self.guide_log = []
        self.stop_at_goal = bool(stop_at_goal)
        self.stop_err = None              # stop_at_goal: where the car stood at the end, m past the destination
        if guide not in ("route", "map", "fused"):
            raise ValueError(f"guide {guide!r}: 'route', 'map' or 'fused'")
        if local_map not in ("oracle", "truth", "model"):
            raise ValueError(f"local_map {local_map!r}: 'oracle', 'truth' or 'model'")
        if local_map == "model" and local_ground is None:
            raise ValueError("local_map 'model' needs local_ground (the model's seg and depth of the rig's images)")
        self._guide_kind = guide
        if local_see and (local_map == "oracle" or not set(local_see) <= {c.name for c in cfg.cameras}):
            raise ValueError(f"local_see {local_see!r}: for a camera local_map ('truth' or 'model'), by the names of "
                             f"the rig's cameras ({[c.name for c in cfg.cameras]})")
        self._local_map_kind, self._local_ground, self._local_see = local_map, local_ground, local_see
        if route is not None:
            self.route = route
        elif via_nav or goal is not None:
            from .navigation import NoRouteError, nav_map_of, nav_route, trip_route
            self._nav_map = nav_map_of(town, nav_map, map_error, map_seed)
            if nav_map == "town":
                self.nav = nav_route(town, rng, L, goal=goal, nav=self._nav_map)
            else:
                self.trip, self.nav, self._nav_map = trip_route(town, rng, L, goal=goal, nav=self._nav_map)
                if map_memory is not None and self.trip is not None:
                    from .memory import LearnedNavMap, MapMemory, trip_start
                    self._memory = map_memory if isinstance(map_memory, MapMemory) else \
                        MapMemory.load(str(map_memory).replace("{town}", str(town.name)))
                    self._nav_map = LearnedNavMap(self._nav_map, self._memory)
                    self.nav = self._nav_map.plan(trip_start(self.trip), self.trip.goal)
            self.nav0 = self.nav                  # as planned at the start (self.nav: the last one, after a reroute)
            if self.nav is None:
                raise NoRouteError(f"no route to {'a destination' if goal is None else goal} in town {town.name}"
                                   + ("" if self.trip is None else f" on the map ({nav_map}"
                                      f"{'' if map_error is None else ', ' + str(map_error)})"))
            self.route = self.nav.route
            if guide in ("map", "fused") and self.trip is not None:
                self._guide = self._new_guide(self.nav, None)
        else:
            r = right_turn_route(town, rng, L) if via_right else give_way_left_route(town, rng, L) if via_left else \
                signal_turn_route(town, rng, L, via_signal) if via_signal else None
            self.route = r if r is not None else \
                ramp_route(town, rng, L) if via_ramp and town.ramps else random_route(town, rng, L)
        if guide in ("map", "fused") and self._guide is None:
            raise ValueError(f"guide={guide!r} needs a route to a destination (via_nav or goal) on a road-level map")
        if self.stop_at_goal and self.nav is None:
            raise ValueError("stop_at_goal needs a route to a destination (via_nav or goal)")
        if map_memory is not None and self._memory is None:
            raise ValueError("map_memory needs a route to a destination (via_nav or goal) on a road-level map")
        self.scene_end = None
        if turn_end is not None:
            z = turn_exit(self.route, town) if via_signal else None
            if z is None:
                from .navigation import NoRouteError
                raise NoRouteError(f"no {via_signal} turn at a signal with a zebra past it in town {town.name}")
            self.scene_end = z[1] + float(turn_end)
        p = self.route.poly.interp(self.route.s_start)
        h = float(self.route.poly.heading(self.route.s_start))
        self.world = World(town, cfg, rng, (p[0], p[1], h), self.route)
        self.weather = make_weather(weather or cfg.weather, rng)
        if self.cfg.renderer in BROWSERS:
            # the town in KeiView before anything draws: a fused guidance's camera map (local_map truth / model)
            # draws its first keyframe in the _update_guide below
            kv = self.keiview()
            kv.load_town(town_seed, cfg.town)
            # lighting from its own stream so the simulation is identical to the KeiSim-rendered episode
            light_rng = np.random.default_rng([0 if episode_seed is None else int(episode_seed), 7707])
            mood = kv.new_episode(light_rng if self.cfg.weather == "random" else None)
            if mood is not None:                # KeiSim Next: its own hours and weathers
                self.weather = replace(self.weather, name=mood)
        self.follower.reset()
        self.s_ego = self.route.s_start
        self.lat = 0.0
        if self._guide is not None:
            self._update_guide(self.world.ego, self.s_ego)
        self.progress = self.route.s_start
        self.last_progress = self.route.s_start
        self.last_progress_t = self.world.t
        self.t0 = self.world.t
        self.infractions = []
        self.distance = 0.0
        self.off_lane_dist = 0.0
        self._off_road = False
        self._hit_ids = set()
        self.done = False
        self.status = "running"
        self._render = render
        self.plan = self.expert.plan()
        return self._obs()

    # ----------------------------------------------------------------- helpers
    def _track(self):
        e = self.world.ego
        s, lat = self.route.poly.project(e.xy, self.s_ego - 4.0, self.s_ego + 25.0)
        self.s_ego, self.lat = s, lat
        self.world.ego_s = s
        if self._guide is not None:
            self._update_guide(e, s)

    def _new_guide(self, nav, old):
        """The guidance from NavRoute nav's map routes (guide "map" or "fused"; old: the one it takes over from, whose
        findings a fused one carries on with)."""
        from .guidance import MapGuidance
        shift = getattr(self._nav_map, "shift", None)
        if self._guide_kind == "fused":
            from .fusion import FusedGuidance
            if old is None:
                return FusedGuidance(nav, self._nav_map, self._new_local_map(), shift, memory=self._memory)
            return FusedGuidance(nav, self._nav_map, old.lm, shift, old.st)
        return MapGuidance(nav, shift)

    def _new_local_map(self):
        """The LocalMap of a fused guidance (reset's local_map)."""
        from .localmap import CameraLocalMap, OracleLocalMap, cut_far
        town, kind = self.assets.town, self._local_map_kind
        if kind == "oracle":
            return OracleLocalMap(town)
        views = self._camera_views()
        return CameraLocalMap(town, cut_far(views, self._local_see) if self._local_see else views)

    def _camera_views(self):
        """views(pose) of a camera LocalMap (reset's local_map 'truth' or 'model')."""
        from .localmap import keiview_views, model_views, sim_views
        kind = self._local_map_kind
        # the episode's world and weather when a view is drawn (reset makes the guidance before the world)
        if kind == "truth" and self.cfg.renderer == "keiview":
            return keiview_views(self.keiview(), self.cfg.cameras, lambda: self.world.scene_state(),
                                 lambda: self.world.t)
        if kind == "truth":
            return sim_views(self.assets.cameras, lambda: self.world.scene_state(), lambda: self.weather)
        return model_views(self._local_ground, self.cfg.cameras,
                           lambda pose: [rgb for rgb, _ in self.render_cameras(want_seg=False)])

    def _update_guide(self, e, s):
        if self._guide_kind == "fused":
            self._guide.update(e.xy, s, e.yaw)
        else:
            self._guide.update(e.xy, s)

    @property
    def elapsed(self):
        return self.world.t - self.t0

    def command(self):
        """The model's command: the world route's turn at its next junction with a choice, or (guide="map") the
        map's (keisim/guidance.py)."""
        if self._guide is not None:
            return self._guide.command()
        return self.route.command(self.s_ego)

    def target_point_world(self):
        if self._guide is not None:
            return self._guide.target_point_world()
        return self.route.target_point_world(self.s_ego)

    def target_point(self, pose=None):
        pose = pose or self.world.ego.pose
        return world_to_local(self.target_point_world(), *pose)

    def route_input(self, pose=None):
        """The route ahead for a route-input model (navigation P3): (points (ROUTE_PTS, 2) float32 in the frame of
        `pose` (the car's by default), goal_d float32). The points are ROUTE_STEP, 2 ROUTE_STEP, ... m along the route
        from the car: the world's route (its lane's centre), or (guide="map") the map's line as the map has it. With
        stop_at_goal they end at the destination (the rest at it) and goal_d is the distance to it along the route,
        the world's or the map's; otherwise goal_d is inf (no destination to stop at) and the world's points go on
        past the route's end as the route does."""
        pose = pose or self.world.ego.pose
        ds = ROUTE_STEP * np.arange(1, ROUTE_PTS + 1)
        if self._guide is not None:
            pts, goal_d = self._guide.route_ahead(ds), self._guide.goal_dist()
        else:
            r = self.route
            end = r.s_end if self.stop_at_goal else r.poly.length
            pts, goal_d = r.poly.interp(np.minimum(self.s_ego + ds, end)), max(0.0, r.s_end - self.s_ego)
        if not self.stop_at_goal:
            goal_d = math.inf
        return world_to_local(pts, *pose).astype(np.float32), np.float32(goal_d)

    def _log_guide(self):
        """guide="map" (or "fused"): how far the map's guidance is from the world route's, now (self.guide_log):
        (distance m between the target points, the angle deg between them seen from the car, the commands differ). The
        world's command for a junction past the destination (the route goes on past it, Route) counts as straight on,
        as the map's is."""
        from .guidance import guidance_error, route_command
        d, ang = guidance_error(self._guide.target_point_world(), self.route.target_point_world(self.s_ego),
                                self.world.ego.xy)
        self.guide_log.append((round(d, 2), round(ang, 2),
                               self._guide.command() != route_command(self.route, self.s_ego)))

    def render_camera(self, offset=None, want_rgb=True, want_seg=True):
        if self.cfg.renderer in BROWSERS:
            return self.keiview().render(self.world.ego.pose, self.world.scene_state(), self.world.t,
                                         want_rgb=want_rgb, want_seg=want_seg, offset=offset)
        cam = self.assets.camera
        return cam.render(self.world.ego.pose, self.world.scene_state(), self.weather, want_rgb=want_rgb,
                          want_seg=want_seg, offset=offset)

    def render_cameras(self, offset=None, want_rgb=True, want_seg=True):
        """[(rgb, seg)] of every camera of the rig (cfg.cameras), all on the same (displaced) rig."""
        if not self.cfg.extra_cameras:
            return [self.render_camera(offset, want_rgb, want_seg)]
        if self.cfg.renderer in BROWSERS:
            return self.keiview().render_rig(self.world.ego.pose, self.world.scene_state(), self.world.t,
                                             want_rgb=want_rgb, want_seg=want_seg, offset=offset)
        state = self.world.scene_state()
        return [cam.render(self.world.ego.pose, state, self.weather, want_rgb=want_rgb, want_seg=want_seg,
                           offset=offset) for cam in self.assets.cameras]

    def render_cameras_depth(self, offset=None, want_rgb=True, want_seg=True):
        """(render_cameras' images, [depth codes uint16 HxW] of every camera): keisim/render/rays.py. KeiView only."""
        if self.cfg.renderer != "keiview":
            raise ValueError(f"depth images need renderer='keiview' (this environment's is {self.cfg.renderer!r}): "
                             "KeiSim's own renderer draws none")
        return self.keiview().render_rig_depth(self.world.ego.pose, self.world.scene_state(), self.world.t,
                                               want_rgb=want_rgb, want_seg=want_seg, offset=offset)

    def virtual_pose(self, offset):
        """Pose of a vehicle whose camera rig is displaced by `offset` (lateral, yaw)."""
        x, y, yaw = self.world.ego.pose
        dl, dyaw = offset[0], offset[1]
        return (x - math.sin(yaw) * dl, y + math.cos(yaw) * dl, yaw + dyaw)

    def render_bev(self, paths=()):
        return self.assets.bev.render(self.world, route=self.route, paths=paths)

    def _obs(self):
        e = self.world.ego
        route_pts, goal_d = self.route_input()
        obs = {
            "speed": e.v,
            "command": self.command(),
            "target_point": self.target_point(),
            "route_pts": route_pts,              # route-input models (navigation P3)
            "goal_d": goal_d,
            "expert": self.plan,
            "pose": e.pose,
            "t": self.elapsed,
        }
        if self._render and (self.cfg.render_rgb or self.cfg.render_seg):
            views = self.render_cameras(want_rgb=self.cfg.render_rgb, want_seg=self.cfg.render_seg)
            obs["rgb"], obs["seg"] = views[0]
            if len(views) > 1:
                obs["rgbs"], obs["segs"] = [v[0] for v in views], [v[1] for v in views]
        return obs

    def expert_action(self):
        return self.expert.act(self.plan)

    def vector_obs(self, radius=50.0, max_agents=32, route_pts=20):
        """Object-level observation in the ego frame (for PlanT-style planners).

        vehicles: (N,7) x, y, yaw, speed, length, width, is_braking
        pedestrians: (M,5) x, y, yaw, speed, crossing
        route: (route_pts,2) route centre line every 2 m ahead
        light: state of the next relevant traffic light (0 red,1 yellow,2 green,3 none)
        """
        e = self.world.ego
        pose = e.pose
        tr, pd = self.world.traffic, self.world.peds
        out = {}
        if tr.n:
            loc = world_to_local(tr.xy, *pose)
            d = np.hypot(loc[:, 0], loc[:, 1])
            idx = np.argsort(d)[:max_agents]
            idx = idx[d[idx] < radius]
            out["vehicles"] = np.column_stack([loc[idx], np.arctan2(np.sin(tr.yaw[idx] - e.yaw), np.cos(tr.yaw[idx] - e.yaw)),
                                               tr.v[idx], tr.dims[idx, 0], tr.dims[idx, 1],
                                               (tr.acc[idx] < -0.4).astype(float)])
        else:
            out["vehicles"] = np.zeros((0, 7))
        if pd.n:
            loc = world_to_local(pd.xy, *pose)
            d = np.hypot(loc[:, 0], loc[:, 1])
            idx = np.argsort(d)[:max_agents]
            idx = idx[d[idx] < radius]
            out["pedestrians"] = np.column_stack([loc[idx], np.arctan2(np.sin(pd.yaw[idx] - e.yaw), np.cos(pd.yaw[idx] - e.yaw)),
                                                  pd.vel[idx], (pd.mode[idx] == pd.CROSS).astype(float)])
        else:
            out["pedestrians"] = np.zeros((0, 5))
        ss = self.s_ego + 2.0 * np.arange(1, route_pts + 1)
        out["route"] = world_to_local(self.route.poly.interp(np.minimum(ss, self.route.poly.length)), *pose)
        out["light"] = self.plan["tl_state"]
        out["speed"] = e.v
        out["command"] = self.command()
        return out

    # -------------------------------------------------------------------- step
    def step(self, action):
        cfg = self.cfg
        a = np.asarray(action, float)
        e = self.world.ego
        reward = 0.0
        prev_progress = self.progress
        for _ in range(cfg.action_repeat):
            s_front_prev = self.s_ego + e.LENGTH / 2
            self.world.step(a, cfg.dt)
            self._track()
            if self._guide_kind == "fused" and self._guide.want_ban is not None:
                self._fused_replan()
            self.distance += e.v * cfg.dt
            s_front = self.s_ego + e.LENGTH / 2
            # red lights
            for s_stop, lid in self.route.stops:
                if s_front_prev < s_stop <= s_front:
                    if self.world.town.signal_state_for_lane(lid, self.world.t) == TL_RED:
                        self._infraction("red_light", lid)
            # not giving way at a zebra (crosswalks at signals)
            if self.world.peds.cw_on:
                for s0c, _, ci, u0, u1, _ in self.route.crossings:
                    if s_front_prev < s0c <= s_front and \
                            self.world.peds.crosswalk_blocked(ci, u0, u1, self.world.t, CW_FAIL):
                        self._infraction("crosswalk", ci)
            # progress
            if self.s_ego > self.progress:
                self.progress = min(self.s_ego, self.route.s_end)
            if self.progress > self.last_progress + 0.5:
                self.last_progress = self.progress
                self.last_progress_t = self.world.t
            # lane / road keeping
            if abs(self.lat) > self.world.town.lanes[self.route.lane_at(self.s_ego)].width / 2 + 0.3:
                self.off_lane_dist += e.v * cfg.dt
            on_road = bool(self.world.town.is_drivable(e.xy[None])[0])
            if not on_road and not self._off_road:
                self._infraction("off_road", 0)
            self._off_road = not on_road
            # collisions
            for kind, idx in self.world.ego_collisions():
                if (kind, idx) not in self._hit_ids:
                    self._hit_ids.add((kind, idx))
                    self._infraction(kind, idx)
                    if cfg.terminate_on_collision:
                        self._finish("collision_" + kind)
            if self.done:
                break
            if abs(self.lat) > cfg.route_deviation and not self._rejoin():
                self._finish("route_deviation")
                break
            if self.stop_at_goal:
                past = self.s_ego - self.route.s_end
                if e.v < GOAL_STAND_V and abs(past) <= GOAL_TOL:
                    self.stop_err = round(float(past), 2)
                    self._finish("success")
                    break
                if past > GOAL_PAST:
                    self._finish("overshoot")
                    break
            elif self.progress >= self.route.s_end - 0.5 or (self.scene_end is not None and self.progress >= self.scene_end):
                self._finish("success")
                break
            if self.world.t - self.last_progress_t > cfg.blocked_timeout:
                self._finish("blocked")
                break
        reward += 0.05 * (self.progress - prev_progress)
        if not self.done:
            self.plan = self.expert.plan()
            if self._guide is not None:
                self._log_guide()
        obs = self._obs() if not self.done else {"speed": e.v}
        info = self.metrics()
        return obs, reward, self.done, info

    def _rejoin(self):
        """reset(reroute=True), the car away from its route to a destination: plan again from the road lane it is on
        (heading its way) to the same destination, and drive on with that route; while it is still in a junction,
        wait. False (the episode ends with route_deviation, as without): rerouting off, no destination, the car on
        no lane, or no route from there."""
        if not self._reroute or self.nav is None:
            return False
        from .navigation import nav_map_of
        town, e = self.world.town, self.world.ego
        near = nav_map_of(town, "town").snap(e.xy, heading=e.yaw, max_dist=REJOIN_D)
        if not near:
            return any(float(np.hypot(*(e.xy - J.pos))) <= J.radius + 2.0 for J in town.junctions)
        nr = self._nav_map.plan(near[0][1], self.nav.goal, ahead=REJOIN_AHEAD)
        if nr is None:
            return False
        self.reroutes.append({"t": round(self.elapsed, 2), "pos": [round(float(v), 1) for v in e.xy],
                              "s": round(self._done_before + self.progress - self.route.s_start, 1),
                              "length": round(nr.length, 1)})
        self._take_route(nr)
        return True

    def _fused_replan(self):
        """guide="fused": the fusion has found an exit ahead that the world does not have (keisim/fusion.py,
        FusedGuidance.want_ban): plan again from the road lane the car is on to the same destination, without that turn
        (and those banned before), and drive on with that route. In a junction, once the car is on a road again."""
        g, town, e = self._guide, self.world.town, self.world.ego
        lane = town.lanes[self.route.lane_at(self.s_ego)]
        if lane.kind != "road":
            return
        from .navigation import LanePos
        ban, g.want_ban = g.want_ban, None
        nr = self._nav_map.plan(LanePos(lane.id, self.route.local_s(self.s_ego)), self.nav.goal, ahead=0.0,
                                bans=set(g.st.bans))
        self.fused_replans.append({"t": round(self.elapsed, 2), "pos": [round(float(v), 1) for v in e.xy],
                                   "s": round(self._done_before + self.progress - self.route.s_start, 1),
                                   "ban": [int(v) for v in ban] if isinstance(ban, tuple) else int(ban),
                                   "length": None if nr is None else round(nr.length, 1)})
        if nr is not None:
            self._take_route(nr)

    def _take_route(self, nr):
        """Drive on with NavRoute nr from where the car is (a reroute or a fused replan)."""
        self._done_before += max(0.0, self.progress - self.route.s_start)
        self.nav, self.route = nr, nr.route
        self.world.route = nr.route
        self.world.darts = []             # the hidden children's lines were on the old route
        if self._guide is not None:
            self._guide = self._new_guide(nr, self._guide)
        self.s_ego = nr.route.s_start
        self._track()
        self.progress = self.last_progress = nr.route.s_start
        self.last_progress_t = self.world.t

    def _infraction(self, kind, idx):
        self.infractions.append({"type": kind, "t": round(self.elapsed, 2), "id": int(idx),
                                 "s": round(self._done_before + self.progress - self.route.s_start, 1)})

    def _finish(self, status):
        if not self.done:
            self.done = True
            self.status = status
            if self._memory is not None:          # map_memory: what this trip found, remembered (navigation P4b)
                self._memory.absorb(self._nav_map, self._guide.st if self._guide_kind == "fused" else None,
                                    self.nav, self.s_ego)

    def metrics(self):
        done = self._done_before                # the routes before a reroute (reset reroute=True)
        rc = float(np.clip((done + self.progress - self.route.s_start) / max(done + self.route.length, 1e-6), 0, 1))
        if self.status == "success":
            rc = 1.0
        pen = 1.0
        for inf in self.infractions:
            pen *= PENALTY.get(inf["type"], 1.0)
        return {
            "status": self.status, "RC": rc, "IS": pen, "DS": rc * pen, "infractions": list(self.infractions),
            "time": round(self.elapsed, 2), "distance": round(self.distance, 1),
            "route_length": round(self.route.length, 1),
            "off_lane_ratio": self.off_lane_dist / max(self.distance, 1e-6),
        }
