import { expect, open, test } from "nsh/test";

test("renders main console and broadcasts demo caption", async () => {
  const app = await open("./App.tsx", {
    width: 1160,
    height: 760,
    platform: "windows",
    clock: {},
  });
  expect(app.texts()).toContain("LiveCaption 即時語音翻譯主控台");
  expect(app.texts()).toContain("掃描 QR Code 加入字幕");

  await app.press("推播測試字幕");
  expect(app.texts().some((t) => t.includes("大家好，今天非常高興能夠跟大家見面。"))).toBe(true);

  await app.press("台語（台文漢字）");
  await app.press("推播測試字幕");
  expect(app.texts().some((t) => t.includes("逐家好，歡迎來到今仔日的現場活動。"))).toBe(true);
});
