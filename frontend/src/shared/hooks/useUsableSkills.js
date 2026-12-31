import { useEffect, useState } from "react";
import apiClient from "../../services/api/client";
import { skillCommands } from "../../utils/slashCommands";

/**
 * The skills a message can name, read each time `wanted` becomes true: they are
 * folders the user may change at any moment. Until they are read, and when they
 * cannot be, the last ones read (none at first).
 */
export default function useUsableSkills(wanted) {
  const [skills, setSkills] = useState([]);
  useEffect(() => {
    if (!wanted) return undefined;
    let live = true;
    apiClient.get("/skills/").then(
      (body) => {
        if (live) setSkills(skillCommands(body?.items));
      },
      () => {
        // The API client recorded the failure; the commands are listed alone.
      }
    );
    return () => {
      live = false;
    };
  }, [wanted]);
  return skills;
}
