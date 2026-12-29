import { skyportalApi } from "../api/skyportalApi";

export type RecommendedTag = "Icare" | "keepaneye" | "notIcare";
export type ScanConfidence = "high" | "medium" | "low";

export interface CandidateScan {
  obj_id: string;
  recommended_tag?: RecommendedTag;
  likely_phenomenon?: string;
  confidence?: ScanConfidence;
  key_evidence?: string[];
  scanner_comment?: string;
  score: number;
  image_score?: number;
  drb: number | null;
  clean_point_source?: boolean;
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
