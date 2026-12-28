"""Read environment / select a skill / await feedback. No command publisher."""
from concurrent.futures import ThreadPoolExecutor
from rclpy.node import Node
from shantui_interfaces.msg import SkillEvent
from shantui_interfaces.srv import GetEnvironment, CallSkill
from .decision import choose


def recommend(view, mode, model):
    """Only this worker may block. It never owns a ROS publisher or vehicle."""
    options = list(view.choices)
    if len(options) <= 1:
        return (options[0] if options else ''), 'forced'
    weights = {'S01':view.decision_h04_kg, 'S02':view.decision_h03_kg}
    if mode == 'rules':
        return min(options, key=weights.get), 'rules'
    try:
        result = model(dict(choices=options,
            remaining={'S01':view.stone_left, 'S02':view.sand_left},
            hoppers={'H03':{'kg':view.decision_h03_kg},'H04':{'kg':view.decision_h04_kg}},
            last=dict(source=view.last_source, gain_kg=view.last_gain_kg)))
        if result in options:
            return result, 'codex'
    except Exception:
        # No exception text or model output is fed to the controller.
        pass
    return options[0], 'fallback'


class Advisor(Node):
    """Independent ROS client. Each request key can launch at most one inference."""
    def __init__(self, namespace, mode, model=choose):
        super().__init__('yard_advisor', namespace=namespace)
        self.mode, self.model = mode, model
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='yard-advisor')
        self.env = self.create_client(GetEnvironment, 'agent/environment')
        self.skill = self.create_client(CallSkill, 'agent/call_skill')
        self.feedback = self.create_subscription(SkillEvent, 'task/events', self.receive, 64)
        self.query = self.choice = self.reply = None
        self.key = None
        self.last_receipt = None
        self.create_timer(.01, self.poll)

    def ready(self):
        return (self.env.service_is_ready() and self.skill.service_is_ready()
                and self.feedback.get_publisher_count() > 0)

    def receive(self, event):
        if event.kind == 'receipt':
            self.last_receipt = (event.run_id, event.delivered, event.source, event.gain_kg)
        if event.kind != 'request':
            return
        key = event.run_id, event.decision_id, event.revision, event.tick
        if key == self.key or self.query or self.choice:
            return
        self.key = key
        self.query = self.env.call_async(GetEnvironment.Request())

    def poll(self):
        if self.reply and self.reply.done():
            result = self.reply.result()
            self.reply = None
            if not result.queued:
                self.get_logger().warning('Selection rejected: '+result.reason)
        if self.query and self.query.done():
            v = self.query.result()
            self.query = None
            receipt = (v.run_id, v.delivered, v.last_source, v.last_gain_kg) if v.delivered else None
            if (not v.ready or not v.awaiting or self.last_receipt != receipt
                    or self.key != (v.run_id, v.decision_id, v.revision, v.snapshot_tick)):
                return
            self.goal = CallSkill.Request(run_id=v.run_id, decision_id=v.decision_id,
                revision=v.revision, snapshot_tick=v.snapshot_tick, skill=v.skill)
            self.choice = self.pool.submit(recommend, v, self.mode, self.model)
        if self.choice and self.choice.done():
            self.goal.source, self.goal.provider = self.choice.result()
            self.choice = None
            self.reply = self.skill.call_async(self.goal)

    def destroy_node(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().destroy_node()
