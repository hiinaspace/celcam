{
  description = "Development environment for cel-camera-sim";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      runtimeLibraries = pkgs.lib.makeLibraryPath [
        pkgs.stdenv.cc.cc.lib
        pkgs.zlib
      ];
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ pkgs.python313 pkgs.uv pkgs.llvmPackages_19.libllvm pkgs.resvg ];
        UV_LINK_MODE = "copy";
        DRJIT_LIBLLVM_PATH = "${pkgs.llvmPackages_19.libllvm.lib}/lib/libLLVM.so.19.1";
        shellHook = ''
          export LD_LIBRARY_PATH="${runtimeLibraries}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export CELCAM_RUN_ROOT="''${CELCAM_RUN_ROOT:-''${XDG_STATE_HOME:-$HOME/.local/state}/celcam/runs}"
        '';
      };
    };
}
