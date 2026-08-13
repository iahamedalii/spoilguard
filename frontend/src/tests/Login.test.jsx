import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { BrowserRouter } from "react-router-dom";
import Login from "../pages/Login";
import { AuthProvider } from "../hooks/useAuth";

vi.mock("../services/api", () => ({
  login: vi.fn(() => Promise.resolve({ token: "fake-token", user: { username: "admin", role: "admin" } })),
}));

function renderLogin() {
  return render(
    <BrowserRouter>
      <AuthProvider>
        <Login />
      </AuthProvider>
    </BrowserRouter>
  );
}

describe("Login page", () => {
  it("renders username and password fields", () => {
    renderLogin();
    expect(screen.getByText("Username")).toBeInTheDocument();
    expect(screen.getByText("Password")).toBeInTheDocument();
  });

  it("has a submit button", () => {
    renderLogin();
    expect(screen.getByRole("button", { name: /log in/i })).toBeInTheDocument();
  });

  it("prefills the demo admin credentials", () => {
    renderLogin();
    const inputs = screen.getAllByRole("textbox");
    expect(inputs[0].value).toBe("admin");
  });

  it("updates username field on change", () => {
    renderLogin();
    const inputs = screen.getAllByRole("textbox");
    fireEvent.change(inputs[0], { target: { value: "newuser" } });
    expect(inputs[0].value).toBe("newuser");
  });
});
