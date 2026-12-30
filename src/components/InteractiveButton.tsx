import type { JSX, ViewStyle } from "nsh";
import { Button } from "nsh/base";

export type ButtonVariant =
  | "primary"
  | "danger"
  | "secondary"
  | "option"
  | "chip"
  | "accent";

export interface InteractiveButtonProps {
  variant?: ButtonVariant;
  selected?: boolean;
  disabled?: boolean;
  style?: ViewStyle;
  onPress?: () => void;
  children?: JSX.Element;
}

/**
 * 具備明確滑鼠懸停（hover）、按壓縮放（active scale/translateY）與選取高亮框線的原生互動按鈕
 */
export function InteractiveButton(props: InteractiveButtonProps) {
  const variant = props.variant ?? "secondary";
  const selected = !!props.selected;
  const disabled = !!props.disabled;

  const basePalette = (): {
    base: ViewStyle;
    hover: ViewStyle;
    active: ViewStyle;
  } => {
    if (variant === "primary") {
      return {
        base: {
          backgroundColor: "#0284c7",
          borderColor: "#38bdf8",
          borderWidth: 1,
          borderRadius: 9,
          paddingHorizontal: 14,
          paddingVertical: 8,
        },
        hover: {
          backgroundColor: "#0ea5e9",
          borderColor: "#7dd3fc",
        },
        active: {
          backgroundColor: "#0369a1",
          borderColor: "#38bdf8",
          transform: [{ scale: 0.96 }, { translateY: 1 }],
        },
      };
    }

    if (variant === "danger") {
      return {
        base: {
          backgroundColor: "#dc2626",
          borderColor: "#f87171",
          borderWidth: 1,
          borderRadius: 9,
          paddingHorizontal: 14,
          paddingVertical: 8,
        },
        hover: {
          backgroundColor: "#ef4444",
          borderColor: "#fca5a5",
        },
        active: {
          backgroundColor: "#b91c1c",
          borderColor: "#f87171",
          transform: [{ scale: 0.96 }, { translateY: 1 }],
        },
      };
    }

    if (variant === "accent") {
      return {
        base: {
          backgroundColor: "#0f766e",
          borderColor: "#2dd4bf",
          borderWidth: 1,
          borderRadius: 8,
          paddingHorizontal: 10,
          paddingVertical: 6,
        },
        hover: {
          backgroundColor: "#14b8a6",
          borderColor: "#5eead4",
        },
        active: {
          backgroundColor: "#115e59",
          borderColor: "#2dd4bf",
          transform: [{ scale: 0.96 }, { translateY: 1 }],
        },
      };
    }

    if (variant === "option") {
      if (selected) {
        return {
          base: {
            backgroundColor: "#0369a1",
            borderColor: "#38bdf8",
            borderWidth: 1.5,
            borderRadius: 10,
            paddingHorizontal: 11,
            paddingVertical: 9,
          },
          hover: {
            backgroundColor: "#0284c7",
            borderColor: "#7dd3fc",
          },
          active: {
            backgroundColor: "#075985",
            transform: [{ scale: 0.98 }, { translateY: 1 }],
          },
        };
      }
      return {
        base: {
          backgroundColor: "#1e293b",
          borderColor: "#334155",
          borderWidth: 1,
          borderRadius: 10,
          paddingHorizontal: 11,
          paddingVertical: 9,
        },
        hover: {
          backgroundColor: "#283548",
          borderColor: "#64748b",
        },
        active: {
          backgroundColor: "#0f172a",
          borderColor: "#38bdf8",
          transform: [{ scale: 0.98 }, { translateY: 1 }],
        },
      };
    }

    if (variant === "chip") {
      if (selected) {
        return {
          base: {
            backgroundColor: "#0284c7",
            borderColor: "#38bdf8",
            borderWidth: 1.5,
            borderRadius: 7,
            paddingHorizontal: 9,
            paddingVertical: 6,
          },
          hover: {
            backgroundColor: "#0ea5e9",
            borderColor: "#7dd3fc",
          },
          active: {
            backgroundColor: "#0369a1",
            transform: [{ scale: 0.95 }, { translateY: 1 }],
          },
        };
      }
      return {
        base: {
          backgroundColor: "#1e293b",
          borderColor: "#334155",
          borderWidth: 1,
          borderRadius: 7,
          paddingHorizontal: 9,
          paddingVertical: 6,
        },
        hover: {
          backgroundColor: "#334155",
          borderColor: "#64748b",
        },
        active: {
          backgroundColor: "#0f172a",
          borderColor: "#38bdf8",
          transform: [{ scale: 0.95 }, { translateY: 1 }],
        },
      };
    }

    // secondary
    return {
      base: {
        backgroundColor: "#1e293b",
        borderColor: "#475569",
        borderWidth: 1,
        borderRadius: 8,
        paddingHorizontal: 11,
        paddingVertical: 7,
      },
      hover: {
        backgroundColor: "#334155",
        borderColor: "#94a3b8",
      },
      active: {
        backgroundColor: "#0f172a",
        borderColor: "#38bdf8",
        transform: [{ scale: 0.96 }, { translateY: 1 }],
      },
    };
  };

  const palette = basePalette();

  return (
    <Button
      disabled={disabled}
      selected={selected}
      onPress={props.onPress}
      style={{
        ...palette.base,
        cursor: disabled ? "not-allowed" : "pointer",
        ...(props.style ?? {}),
      }}
      hoverStyle={disabled ? undefined : palette.hover}
      activeStyle={disabled ? undefined : palette.active}
      disabledStyle={{ opacity: 0.5 }}
    >
      {props.children}
    </Button>
  );
}
