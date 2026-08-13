import { describe, it, expect, vi, beforeEach } from "vitest";

vi.mock("axios", () => {
  const mockGet = vi.fn(() => Promise.resolve({ data: [{ shipment_id: 1, cargo_type: "Orange" }] }));
  const mockPost = vi.fn(() => Promise.resolve({ data: { token: "abc" } }));
  return {
    default: {
      create: vi.fn(() => ({
        get: mockGet,
        post: mockPost,
        interceptors: { request: { use: vi.fn() } },
      })),
    },
  };
});

describe("api service", () => {
  it("getShipments resolves to an array", async () => {
    const { getShipments } = await import("../services/api");
    const result = await getShipments();
    expect(Array.isArray(result)).toBe(true);
    expect(result[0].shipment_id).toBe(1);
  });

  it("login resolves with a token", async () => {
    const { login } = await import("../services/api");
    const result = await login("admin", "admin123");
    expect(result.token).toBe("abc");
  });
});
