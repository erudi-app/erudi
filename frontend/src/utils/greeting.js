/**
 * The part of the day the home page's greeting names (`chat:home.greeting.<period>`):
 * morning from 5:00, afternoon from 12:00, evening from 18:00 until 5:00 the
 * next day, in the computer's local time.
 * @param {Date} [now]
 * @returns {"morning" | "afternoon" | "evening"}
 */
export function greetingPeriod(now = new Date()) {
  const hour = now.getHours();
  if (hour >= 5 && hour < 12) return "morning";
  if (hour >= 12 && hour < 18) return "afternoon";
  return "evening";
}
