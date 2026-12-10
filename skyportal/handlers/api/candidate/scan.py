import os

from tornado.ioloop import IOLoop

from baselayer.app.access import auth_or_token
from baselayer.app.env import load_env

from ....utils.assistant import is_enabled
from ....utils.candidate_scanning import ScanError, load_candidate_inputs, scan
from ...base import BaseHandler

_, cfg = load_env()


class CandidateScanHandler(BaseHandler):
    @auth_or_token
    async def post(self, obj_id):
        """
        ---
        summary: Scan a candidate with the vision model
        description: >
            Look at the new, reference and difference cutouts, the light curve,
            auto-annotations, and the broker score of a candidate, and return a
            score, the defects seen, a short justification and a suggested action.
            Nothing is saved.
        tags:
          - candidates
        parameters:
          - in: path
            name: obj_id
            required: true
            schema:
              type: string
        responses:
          200:
            content:
              application/json:
                schema: Success
        """
        has_env_vlm = bool(
            os.environ.get("SCANNING_LOCAL_BASE_URL")
            or os.environ.get("SCANNING_LLM_BASE_URL")
        )
        if not is_enabled(cfg) and not has_env_vlm:
            return self.error("No assistant or vision model is configured on this instance.")

        async with self.AsyncSession() as session:
            inputs = await load_candidate_inputs(session, obj_id, session.user_or_token)
        if inputs is None:
            return self.error(f"Cannot find object {obj_id}.")

        try:
            result = await IOLoop.current().run_in_executor(
                None, lambda: scan(inputs, cfg.get("app.assistant"))
            )
        except ScanError as exc:
            return self.error(str(exc))

        return self.success(data=result)