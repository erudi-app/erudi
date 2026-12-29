import React, { useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import WelcomeModal from "./modals/WelcomeModal";
import HardwareLoadingPopup from "./LoadingPopup";
import apiClient from "../services/api/client";
import { transformAppStartupInfo } from "../utils/hardwareTransform";
import { createLogger } from "../utils/logger";

const log = createLogger("WelcomeDialog");

/**
 * The first-launch welcome dialog, over the home page while no model is
 * installed (`active`). The first time it becomes active it asks the backend
 * whether the dialog was ever shown (`GET /startup/welcome-popup`, which marks
 * it shown); a first launch then reads the computer's evaluation
 * (`GET /hardware/app_startup`) for the dialog to show. Closing it while that
 * evaluation still runs opens the "evaluating your computer" popup instead.
 * It closes on its own when a model arrives (`active` false).
 */
export default function WelcomeDialog({ active }) {
  const { t } = useTranslation();
  const askedRef = useRef(false);
  const [firstLaunch, setFirstLaunch] = useState(false);
  const [dismissed, setDismissed] = useState(false);
  const [hardwareInfo, setHardwareInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [showLoadingPopup, setShowLoadingPopup] = useState(false);

  useEffect(() => {
    if (!active || askedRef.current) return;
    // Asked once per page: the backend marks the dialog shown on the first
    // answer, so a second question would always hear "already shown".
    askedRef.current = true;
    const ask = async () => {
      try {
        const data = await apiClient.get("/startup/welcome-popup");
        if (data?.has_already_displayed) return;
        setFirstLaunch(true);
      } catch (error) {
        // The dialog is simply not shown: degraded.
        log.warn("Failed to fetch the welcome popup status", error);
        return;
      }
      try {
        const data = await apiClient.get("/hardware/app_startup");
        setHardwareInfo(transformAppStartupInfo(data));
      } catch (error) {
        // The dialog's score depends on this answer.
        log.error("Failed to fetch the hardware evaluation", error);
        setHardwareInfo({
          backend_type: "unknown",
          error: t("landing:messages.hardwareEvaluationFailed"),
        });
      } finally {
        setLoading(false);
      }
    };
    ask();
  }, [active, t]);

  const close = () => {
    if (loading) {
      setShowLoadingPopup(true);
      return;
    }
    setDismissed(true);
  };

  const open = active && firstLaunch && !dismissed;
  return (
    <>
      <WelcomeModal isOpen={open} onClose={close} hardwareInfo={hardwareInfo} loading={loading} />
      <HardwareLoadingPopup
        show={open && showLoadingPopup}
        loading={loading}
        onClose={() => setShowLoadingPopup(false)}
      />
    </>
  );
}

WelcomeDialog.propTypes = {
  active: PropTypes.bool.isRequired,
};
