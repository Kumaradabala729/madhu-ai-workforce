import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MADHU · AI Workforce",
  description: "Review AI employee activity and task outcomes.",
  icons: { icon: "/brand.svg" },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
