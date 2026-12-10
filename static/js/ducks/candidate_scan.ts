import { skyportalApi } from "../api/skyportalApi";

export interface CandidateScan {
  obj_id: string;
  score: number;
  drb: number | null;
  defects: string[];
  justification: string;
  suggested_action: "save" | "reject" | "review";
  missing_images: string[];
}

export const candidateScanApi = skyportalApi.injectEndpoints({
  endpoints: (build) => ({
    scanCandidate: build.mutation<CandidateScan, string>({
      query: (obj_id) => ({
        url: `api/candidates/${obj_id}/scan`,
        method: "POST",
      }),
    }),
  }),
});

export const { useScanCandidateMutation } = candidateScanApi;